"""
Evaluation for the ReDiF EDM/ImageNet-64 student.

This is the ImageNet counterpart of the SD/COCO evaluation script. The COCO one cannot be reused:
it is prompt-driven, builds a StableDiffusionPipeline, and scores CLIP image-text alignment against
captions. Here conditioning is a class label, samples are 64x64, and the model is an EDM pickle.

What it reports
---------------
  FID                 student vs. the reference set (real ImageNet images if you have them,
                      otherwise the teacher's own samples -- see --ref).
  FID_teacher         teacher vs. the same reference set. The gap FID - FID_teacher is the part of
                      the degradation actually caused by distillation, as opposed to by the teacher.
  paired_*            per-pair student-vs-teacher agreement from the SAME (z_T, class): CLIP / DINOv3
                      cosine, LPIPS, MSE. This is the training reward measured on held-out pairs, so
                      compare it against the training curve to detect overfitting to the pool.
  precision/recall/   PRDC on DINOv3 features (fidelity vs. diversity; FID alone hides mode collapse,
  density/coverage    which is the failure mode RL fine-tuning is most prone to).
  class_acc           Top-1 agreement of a pretrained ImageNet classifier with the conditioning
                      label -- does the student still generate the class it was asked for?

Real evaluation data
--------------------
With --ref real (the default) the script needs a folder of real ImageNet images. If --real_dir
does not exist or holds too few images it is downloaded automatically (streamed from HuggingFace,
the full dataset is never pulled) into <repo>/../../../Dataset/imagenet_val_64. Override with
--real_dir, or forbid it with --no_download. Teacher images are NEVER regenerated for this:
--source cache still reuses the teacher pool built during training.

Caching
-------
Everything expensive is cached and reused on the next run:
  <dataset>/../real_in64_<filter>.pt                preprocessed real reference images, shared by
                                                   every run (override with --real_cache)
  <out_dir>/samples_<ckpt>_steps<S>_eta<E>_<split>.pt        student uint8 samples
  <out_dir>/metrics_<ckpt>_steps<S>_eta<E>_n<N>_<ref>_<split>.json   one file per (ckpt, config)

Neither cache carries an image count: both hold a prefix of one fixed ordering, so a 50k cache
serves a 10k run, and going 10k -> 50k only generates (or preprocesses) the missing 40k. A
fingerprint of the (latents, classes) prefix guards the sample cache; the file count of the real
folder guards the reference cache. The metrics filenames DO carry the count, because every FID
depends on it.

Usage
-----
  python eval_imagenet_edm.py \\
      --student_ckpt logs/<run>/steps4/best.pt \\
      --edm_repo /path/to/edm \\
      --num_images 10000 --ref real

  # against the teacher instead of real data:
  python eval_imagenet_edm.py --student_ckpt ... --ref teacher
"""

import argparse
import glob
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
# scripts/ -> ddpo-pytorch-main/ -> ddpo-pytorch-main/ -> diffusion_distillation/
DATA_ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir, os.pardir, "Dataset"))
DEFAULT_REAL_DIR = os.path.join(DATA_ROOT, "imagenet_val_64")

# Tried in order when the real-image folder is missing. All ImageNet mirrors on HuggingFace
# require accepting the licence once; `huggingface-cli login` afterwards is enough.
HF_CANDIDATES = [
    ("benjamin-paine/imagenet-1k-64x64", "validation"),
    ("evanarlian/imagenet_1k_resized_256", "val"),
    ("ILSVRC/imagenet-1k", "validation"),
]

IMAGE_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.JPEG", "*.webp", "*.JPG")


def load_train_module():
    """Reuse the sampler / loader / reward code from the training script."""
    path = os.path.join(HERE, "train_ppo_imagenet_edm.py")
    spec = importlib.util.spec_from_file_location("redif_train", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["redif_train"] = mod
    spec.loader.exec_module(mod)
    return mod


T = load_train_module()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--student_ckpt", type=str, required=True, help="e.g. logs/<run>/steps4/best.pt")
    p.add_argument("--teacher_pkl", type=str,
                   default="https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-imagenet-64x64-cond-adm.pkl")
    p.add_argument("--ckpt_dir", type=str, default="./checkpoints")
    p.add_argument("--edm_repo", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda")

    p.add_argument("--source", type=str, default="cache", choices=["cache", "fresh"],
                   help="cache = reuse the teacher images already generated for training "
                        "(--teacher_cache), no teacher sampling at all. fresh = generate new "
                        "held-out (z_T, class) pairs with the teacher (expensive: 511 NFE each).")
    p.add_argument("--teacher_cache", type=str, default="/media/external20/amirhossein_tighkhorshid/diffusion_distillation/ddpo-pytorch-main/ddpo-pytorch-main/teacher_cache_in64.pt")
    p.add_argument("--pool_seed", type=int, default=1234,
                   help="Must match the training run, otherwise the cached teacher images do not "
                        "correspond to the latents rebuilt here.")
    p.add_argument("--num_pairs", type=int, default=1000, help="Pool size used during training.")
    p.add_argument("--num_images", type=int, default=0,
                   help="0 => all cached pairs (source=cache) or 10000 (source=fresh).")
    p.add_argument("--gen_batch", type=int, default=64)
    p.add_argument("--eval_seed", type=int, default=12345,
                   help="Only used with --source fresh: a seed deliberately different from "
                        "--pool_seed, so the pairs scored were never trained on.")
    p.add_argument("--num_classes_used", type=int, default=1000)

    p.add_argument("--student_steps", type=int, default=0,
                   help="0 => take it from the checkpoint.")
    p.add_argument("--student_eta", type=float, default=0.0,
                   help="0 = deterministic Euler at eval time (report this as the headline number). "
                        "Set it to the training eta to measure the stochastic policy itself.")
    p.add_argument("--teacher_steps", type=int, default=256)
    p.add_argument("--skip_teacher", action="store_true",
                   help="Reuse a previously written teacher sample cache.")
    p.add_argument("--teacher_eval_cache", type=str, default=None,
                   help="With --source fresh: where the held-out teacher images are stored. Point every "
                        "run at the same file so the 50k teacher set is generated once, not once per "
                        "checkpoint. Default: <out_dir>/eval_teacher_n<N>_seed<S>.pt.")
    p.add_argument("--fid_only", action="store_true",
                   help="Only compute student FID against the real set. Skips teacher sampling, "
                        "FID_teacher, paired metrics, PRDC and class accuracy.")

    # ---- generated-sample cache -------------------------------------------------------------
    p.add_argument("--sample_cache", type=str, default=None,
                   help="Where to store this checkpoint's generated images. Default: "
                        "<out_dir>/samples_<ckpt>_steps<S>_eta<E>_<split>.pt. Grows in place, so "
                        "it is shared by runs with different --num_images.")
    p.add_argument("--regen", action="store_true",
                   help="Ignore an existing sample cache and generate the images again.")
    p.add_argument("--no_save_samples", action="store_true",
                   help="Do not write the generated images to disk (they are large).")
    p.add_argument("--save_png", type=int, default=0,
                   help="Also dump this many student samples as PNGs for eyeballing (0 = none).")

    p.add_argument("--ref", type=str, default="real", choices=["real", "teacher"],
                   help="real = FID against actual ImageNet images (reported for BOTH student and "
                        "teacher). teacher = fallback when no ImageNet data is available; then only "
                        "the student-vs-teacher distance is meaningful.")
    p.add_argument("--real_dir", type=str, default=DEFAULT_REAL_DIR,
                   help="Folder of ImageNet images, globbed recursively. Downloaded here if absent.")
    p.add_argument("--num_real", type=int, default=10000,
                   help="How many real images to use. Independent of the number of generated samples: "
                        "a larger real set costs almost nothing and lowers FID variance.")
    p.add_argument("--real_seed", type=int, default=0,
                   help="Seed for subsampling the real folder; fixed => reproducible reference set.")
    p.add_argument("--real_resize", type=str, default="box", choices=["box", "bicubic"],
                   help="Downsampling filter for real images. box matches the standard downsampled-"
                        "ImageNet-64 protocol EDM was trained and evaluated on; bicubic does not, and "
                        "shifts FID by a non-trivial amount.")
    p.add_argument("--real_cache", type=str, default=None,
                   help="Path for the preprocessed 64x64 real-image tensor. Default: "
                        "<parent of --real_dir>/real_in64_<filter>.pt, i.e. shared by all runs.")
    p.add_argument("--hf_dataset", type=str, default=None,
                   help="Force a specific HuggingFace dataset for the download, e.g. "
                        "'benjamin-paine/imagenet-1k-64x64'. Default: try a built-in list.")
    p.add_argument("--hf_split", type=str, default=None, help="Split to use with --hf_dataset.")
    p.add_argument("--no_download", action="store_true",
                   help="Fail instead of downloading real images.")
    p.add_argument("--fid_batch", type=int, default=512)

    p.add_argument("--reward_fn", type=str, default="clip+dino+lpips+mse",
                   help="Paired student-vs-teacher metrics to report.")
    p.add_argument("--reward_weights", type=str, default=None)
    p.add_argument("--clip_model", type=str, default="openai/clip-vit-base-patch32")
    p.add_argument("--dino_model", type=str, default="vit_base_patch16_dinov3.lvd1689m")
    p.add_argument("--dino_tokens", type=str, default="patch", choices=["patch", "cls"])
    p.add_argument("--perception_model", type=str, default="vit_pe_core_base_patch16_224.fb")
    p.add_argument("--reward_resolution", type=int, default=224)
    p.add_argument("--lpips_resolution", type=int, default=64)
    p.add_argument("--kl_bins", type=int, default=32)

    p.add_argument("--classifier", type=str, default="resnet50.a1_in1k",
                   help="timm ImageNet classifier for the class-consistency check. Empty to skip.")
    p.add_argument("--prdc_k", type=int, default=5)
    p.add_argument("--prdc_samples", type=int, default=5000,
                   help="PRDC is O(n^2) in memory; subsample to this many images.")

    p.add_argument("--out_dir", type=str, default=None,
                   help="Defaults to the directory of --student_ckpt.")
    p.add_argument("--sigma_min", type=float, default=0.002)
    p.add_argument("--sigma_max", type=float, default=80.0)
    p.add_argument("--rho", type=float, default=7.0)
    return p.parse_args()


# ---------------------------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------------------------


@torch.no_grad()
def student_sample(net, latents, labels, sigmas, eta):
    """Same ancestral Euler step as training, but tolerant of eta=0 (pure deterministic Euler)."""
    x = latents * sigmas[0]
    for i in range(len(sigmas) - 1):
        s_from, s_to = float(sigmas[i]), float(sigmas[i + 1])
        s_down, s_up = T.ancestral_coeffs(s_from, s_to, eta)
        mean, _ = T.edm_step_mean(net, x, s_from, s_down, labels)
        x = mean.float()
        if s_up > 0:
            x = x + s_up * torch.randn_like(x)
    return x


def build_eval_set(args, net):
    """Return (latents [N,C,H,W] cpu, classes [N], teacher_u8 [N,3,64,64] or None, split tag).

    source=cache: rebuild the training PairPool from --pool_seed/--num_pairs (PairPool is fully
    deterministic given the seed, so the latents match the ones whose teacher images were cached)
    and read the teacher images straight off disk. No teacher forward passes at all.
    """
    if args.source == "cache":
        if not os.path.exists(args.teacher_cache):
            raise FileNotFoundError(f"{args.teacher_cache} not found -- run training (or "
                                    "--precompute_only) first, or use --source fresh.")
        blob = torch.load(args.teacher_cache, map_location="cpu")
        print(f"[cache] {os.path.abspath(args.teacher_cache)}: pool_seed={blob.get('pool_seed')}, "
              f"num_pairs={blob.get('num_pairs')}, teacher_steps={blob.get('teacher_steps')}")
        if blob["pool_seed"] != args.pool_seed:
            raise ValueError(
                f"Cache was built with pool_seed={blob['pool_seed']} but you passed {args.pool_seed}. "
                "The latents rebuilt here would not correspond to the cached teacher images.")
        if blob["num_pairs"] != args.num_pairs:
            # Adopt the cache's pool size: a different size changes the class labels, not just the
            # count, so the pool must be rebuilt at exactly the size the cache was written with.
            print(f"[cache] adopting the cached pool size ({args.num_pairs} -> {blob['num_pairs']})")
            args.num_pairs = blob["num_pairs"]
        pool = T.PairPool(args.num_pairs, args.num_classes_used, net.label_dim,
                          net.img_channels, net.img_resolution, args.pool_seed)
        n = args.num_images or pool.n
        n = min(n, pool.n)
        idx = torch.arange(n)
        lat, cls = pool.batch(idx)
        print(f"[gen] reusing {n} cached teacher images from {args.teacher_cache} "
              f"({blob['teacher_steps']}-step Heun) -- no teacher sampling needed")
        return lat, cls, blob["images"][idx], "train_pool"

    g = torch.Generator().manual_seed(args.eval_seed)
    n = args.num_images or 10000
    cls = torch.randint(0, min(args.num_classes_used, net.label_dim), (n,), generator=g)
    lat = torch.randn(n, net.img_channels, net.img_resolution, net.img_resolution, generator=g)
    return lat, cls, None, "held_out"


@torch.no_grad()
def sample_batched(net, latents, classes, args, device, kind, sigmas=None, eta=0.0):
    """Sample from fixed latents/classes so student and teacher share every (z_T, class) pair."""
    n = len(latents)
    out = torch.empty(n, net.img_channels, net.img_resolution, net.img_resolution, dtype=torch.uint8)
    for start in range(0, n, args.gen_batch):
        idx = torch.arange(start, min(start + args.gen_batch, n))
        lat = latents[idx].to(device)
        labels = T.one_hot_labels(classes[idx], net.label_dim, device)
        if kind == "student":
            img = student_sample(net, lat, labels, sigmas, eta)
        else:
            img = T.teacher_sample(net, lat, labels, args.teacher_steps,
                                   args.sigma_min, args.sigma_max, args.rho, lambda: torch.no_grad())
        out[idx] = T.to_uint8(img).cpu()
        print(f"\r  [{kind}] {idx[-1].item() + 1}/{n}", end="", flush=True)
    print()
    return out


def eval_signature(latents, classes, k=256):
    """Fingerprint of the evaluation set, over a FIXED-size prefix.

    The prefix is what makes the sample cache reusable across different --num_images: a run with
    n=50000 and a run with n=10000 hash the same 256 pairs, so the smaller run can read the larger
    cache. It is also the safety check that makes that legal. With --source cache the eval set is
    a prefix of the pool and the reuse is exact; with --source fresh it is NOT -- the generator
    draws classes then latents, so a different n shifts the latents even though the classes may
    line up. Comparing latents (not just classes) catches that and forces a regeneration.

    Edge case: when n < k the prefix is the whole set, so a run with n=100 and one with n=10000
    hash differently and do not share a cache. That is conservative, never wrong, and irrelevant
    at the sample counts FID needs.
    """
    h = hashlib.sha1()
    k = min(k, len(latents))
    h.update(latents[:k].detach().cpu().contiguous().numpy().tobytes())
    h.update(classes[:k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def dump_pngs(images_u8, classes, directory, k):
    """Write the first k samples as PNGs, for a quick visual check of the checkpoint."""
    from PIL import Image
    os.makedirs(directory, exist_ok=True)
    k = min(k, len(images_u8))
    for i in range(k):
        arr = images_u8[i].permute(1, 2, 0).numpy()
        Image.fromarray(arr).save(os.path.join(directory, f"{i:05d}_cls{int(classes[i]):04d}.png"))
    print(f"[gen] wrote {k} PNGs to {directory}")


# ---------------------------------------------------------------------------------------------
# Real evaluation data: presence check + automatic streaming download
# ---------------------------------------------------------------------------------------------


def list_images(directory):
    if not os.path.isdir(directory):
        return []
    paths = []
    for e in IMAGE_EXTS:
        paths += glob.glob(os.path.join(directory, "**", e), recursive=True)
    return sorted(set(paths))


def center_crop_resize(im, resolution, resample):
    """Square centre crop then down-sample, matching the ADM/EDM ImageNet-64 preprocessing."""
    from PIL import Image
    filt = Image.BOX if resample == "box" else Image.BICUBIC
    w, h = im.size
    side = min(w, h)
    im = im.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
    return im.resize((resolution, resolution), filt)


def _stream_split(dataset, split, n, dest_dir, resolution, resample, seed):
    """Write n images from a streamed HuggingFace split into dest_dir as 64x64 PNGs."""
    from datasets import load_dataset
    ds = load_dataset(dataset, split=split, streaming=True)
    # Shuffling the stream keeps the subset class-balanced: the student covers all 1000 classes
    # uniformly, so a class-ordered prefix would be the wrong reference distribution.
    ds = ds.shuffle(seed=seed, buffer_size=min(10000, max(1000, 5 * n)))
    os.makedirs(dest_dir, exist_ok=True)
    saved = len(list_images(dest_dir))  # resume a download that was interrupted
    if saved:
        print(f"[real] {saved} images already in {dest_dir}, continuing from there")
    for rec in ds:
        if saved >= n:
            break
        im = rec.get("image", rec.get("img", rec.get("jpg")))
        if im is None:
            raise RuntimeError(f"No image column in {dataset}; columns are {list(rec)}.")
        center_crop_resize(im.convert("RGB"), resolution, resample).save(
            os.path.join(dest_dir, f"{saved:06d}.png"))
        saved += 1
        if saved % 250 == 0:
            print(f"\r  [real] downloaded {saved}/{n}", end="", flush=True)
    print()
    return saved


def download_imagenet_val(dest_dir, n, resolution, resample, seed, dataset=None, split=None):
    """Download an ImageNet validation subset into dest_dir. Streaming: the full set is never pulled."""
    try:
        import datasets  # noqa: F401
    except ImportError as e:
        raise RuntimeError("`pip install datasets` is needed to download the evaluation set, "
                           "or point --real_dir at an existing ImageNet folder.") from e

    candidates = [(dataset, split or "validation")] if dataset else HF_CANDIDATES
    errors = []
    for ds_name, ds_split in candidates:
        print(f"[real] downloading {n} images from {ds_name}:{ds_split} -> {dest_dir}")
        try:
            got = _stream_split(ds_name, ds_split, n, dest_dir, resolution, resample, seed)
            if got >= n:
                return dest_dir
            errors.append(f"{ds_name}: only {got} images")
        except Exception as e:  # gated repo, missing split, network, ...
            print(f"[real] {ds_name} failed: {type(e).__name__}: {e}")
            errors.append(f"{ds_name}: {type(e).__name__}")

    raise RuntimeError(
        "Could not fetch an ImageNet validation subset automatically (" + "; ".join(errors) + ").\n"
        "Every ImageNet mirror on HuggingFace is licence-gated: open the dataset page, accept the "
        "terms once, run `huggingface-cli login`, then rerun. Alternatively copy any folder of "
        f"ImageNet val images to {dest_dir} (any layout, globbed recursively) and rerun.")


def real_cache_path(args):
    """Where the preprocessed 64x64 reference tensor lives.

    Next to the dataset, not next to the checkpoint: it depends only on (--real_dir, filter, seed)
    and is shared by every checkpoint of every run, so one copy is enough. No image count in the
    name -- the selection is a prefix of one fixed permutation, so a 50k cache serves a 10k run.
    """
    if args.real_cache:
        return args.real_cache
    parent = os.path.dirname(os.path.abspath(args.real_dir.rstrip("/\\")))
    return os.path.join(parent, f"real_in64_{args.real_resize}.pt")


def load_real_cache(cache, n, resize, seed, num_paths):
    """Return the first n images of a compatible cache, or None if it cannot be reused.

    The prefix reuse is only legal while the selection is unchanged, and the selection is
    rng(seed).permutation(len(paths))[:n] -- it depends on how many files are in the folder. So the
    file count is stored and checked: if the folder has grown (e.g. a download topped it up), the
    permutation is different and the cache is rebuilt rather than silently mixed.
    """
    if not cache or not os.path.exists(cache):
        return None
    blob = torch.load(cache, map_location="cpu")
    if blob.get("resize") != resize or blob.get("seed") != seed or blob.get("n", 0) < n:
        return None
    if blob.get("num_paths") != num_paths:
        if num_paths >= n:
            print(f"[real] {cache} was built from a folder of {blob.get('num_paths')} images but "
                  f"{num_paths} are there now -- the subset would differ, rebuilding")
            return None
        # Not enough files on disk to rebuild anyway (the raw folder may have been deleted to save
        # space). Reusing the cache is the only option left, and it is a valid reference set.
        print(f"[real] warning: {cache} was built from a folder of {blob.get('num_paths')} images, "
              f"{num_paths} found now; reusing the cache as-is")
    print(f"[real] loaded {n}/{blob['n']} cached images from {cache}")
    return blob["images"][:n]


def ensure_real_images(args, n, resolution=64):
    """Check that enough real images exist, download them if not, then load n of them as uint8."""
    cache = real_cache_path(args)
    have = len(list_images(args.real_dir))
    hit = load_real_cache(cache, n, args.real_resize, args.real_seed, have)
    if hit is not None:
        return hit

    print(f"[real] {args.real_dir}: {have} images found, {n} needed")
    if have < n:
        if args.no_download:
            raise RuntimeError(f"{args.real_dir} has {have} images, need {n}, --no_download set.")
        os.makedirs(os.path.dirname(os.path.abspath(args.real_dir)), exist_ok=True)
        download_imagenet_val(args.real_dir, n, resolution, args.real_resize,
                              args.real_seed, args.hf_dataset, args.hf_split)
    return load_real_images(args.real_dir, n, resolution, args.real_resize, cache, args.real_seed)


def load_real_images(real_dir, n, resolution=64, resize="box", cache=None, seed=0):
    """Preprocess a folder of ImageNet images into uint8 [N,3,64,64].

    Two details that quietly ruin FID if you get them wrong:

    * Ordering. A recursive glob over an ImageNet directory comes back sorted by class folder, so
      taking the first N images would give you a handful of classes. The paths are shuffled with a
      fixed seed first, which keeps the reference set class-balanced and reproducible.
    * Filter. Downsampled ImageNet-64 (Chrabaszcz et al.) is built with a box filter, and that is
      the distribution EDM was trained on. Using bicubic here makes the reference sharper than the
      training data and inflates FID for both models.
    """
    from PIL import Image
    paths = list_images(real_dir)
    if len(paths) < n:
        raise RuntimeError(f"Found only {len(paths)} images under {real_dir}, need {n}.")
    num_paths = len(paths)
    rng = np.random.default_rng(seed)
    paths = [paths[i] for i in rng.permutation(num_paths)[:n]]

    out = torch.empty(n, 3, resolution, resolution, dtype=torch.uint8)
    for i, path in enumerate(paths):
        im = Image.open(path).convert("RGB")
        if im.size != (resolution, resolution):
            im = center_crop_resize(im, resolution, resize)
        out[i] = torch.from_numpy(np.array(im)).permute(2, 0, 1)
        if (i + 1) % 1000 == 0:
            print(f"\r  [real] {i + 1}/{n}", end="", flush=True)
    print()
    if cache:
        try:
            torch.save({"images": out, "n": n, "resize": resize, "seed": seed,
                        "num_paths": num_paths}, cache)
            print(f"[real] cached to {cache}")
        except OSError as e:
            # Not fatal: the cache sits next to the dataset, which may be read-only.
            print(f"[real] could not write {cache} ({e}); continuing without a cache")
    return out


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------


@torch.no_grad()
def compute_fid(real_u8, fake_u8, device, batch=128):
    from torchmetrics.image.fid import FrechetInceptionDistance
    fid = FrechetInceptionDistance(normalize=False).to(device)
    for tag, arr, is_real in (("real", real_u8, True), ("fake", fake_u8, False)):
        for i in range(0, len(arr), batch):
            x = arr[i:i + batch].to(device)
            # Inception expects >=75px; the 64px samples are upsampled, exactly as EDM's own FID does.
            x = F.interpolate(x.float(), size=(299, 299), mode="bilinear",
                              align_corners=False).clamp(0, 255).to(torch.uint8)
            fid.update(x, real=is_real)
    return float(fid.compute())


def pairwise_distances(a, b):
    a2 = (a * a).sum(1).reshape(-1, 1)
    b2 = (b * b).sum(1).reshape(1, -1)
    return np.sqrt(np.maximum(a2 + b2 - 2.0 * a @ b.T, 0.0))


def compute_prdc(real_features, fake_features, nearest_k=5):
    d_rr = pairwise_distances(real_features, real_features)
    d_ff = pairwise_distances(fake_features, fake_features)
    rk = np.sort(d_rr, axis=1)[:, nearest_k]
    fk = np.sort(d_ff, axis=1)[:, nearest_k]
    d_fr = pairwise_distances(fake_features, real_features)
    d_rf = pairwise_distances(real_features, fake_features)

    precision = (d_fr.min(axis=1) <= rk[np.argmin(d_fr, axis=1)]).mean()
    recall = (d_rf.min(axis=1) <= fk[np.argmin(d_rf, axis=1)]).mean()
    density = ((d_fr.T <= rk.reshape(-1, 1)).sum(axis=1) / float(nearest_k)).mean()
    coverage = ((d_fr.T <= rk.reshape(-1, 1)).sum(axis=1) > 0).mean()
    return {"precision": float(precision), "recall": float(recall),
            "density": float(density), "coverage": float(coverage)}


@torch.no_grad()
def dino_features(bank, images_u8, device, batch=128):
    """Global (CLS) DINOv3 descriptors for PRDC -- patch tokens would be far too large here."""
    saved, bank.dino_tokens = bank.dino_tokens, "cls"
    feats = []
    for i in range(0, len(images_u8), batch):
        x01 = T.to_unit(images_u8[i:i + batch]).to(device)
        feats.append(bank._embed_dino(x01).float().cpu().numpy())
    bank.dino_tokens = saved
    return np.concatenate(feats, 0)


@torch.no_grad()
def class_accuracy(model_name, images_u8, classes, device, batch=128):
    import timm
    clf = timm.create_model(model_name, pretrained=True).to(device).eval()
    cfg = timm.data.resolve_data_config({}, model=clf)
    mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1)
    size = cfg["input_size"][-1]

    correct = 0
    for i in range(0, len(images_u8), batch):
        x = T.to_unit(images_u8[i:i + batch]).to(device)
        x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)
        pred = clf((x - mean) / std).argmax(dim=-1).cpu()
        correct += (pred == classes[i:i + batch]).sum().item()
    del clf
    torch.cuda.empty_cache()
    return correct / len(images_u8)


@torch.no_grad()
def paired_metrics(bank, student_u8, teacher_u8, classes, batch=64):
    """Reward terms evaluated on held-out pairs. Reuses the training-time reward implementations."""
    acc = {}
    for i in range(0, len(student_u8), batch):
        s_pm1 = T.to_unit(student_u8[i:i + batch]) * 2 - 1
        _, parts = bank(s_pm1, teacher_u8[i:i + batch], classes=classes[i:i + batch])
        for k, v in parts.items():
            acc.setdefault(k, []).append(v)
    return {f"paired_{k}": float(torch.cat(v).mean()) for k, v in acc.items()}


# ---------------------------------------------------------------------------------------------


def main():
    args = parse_args()
    device = args.device
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.student_ckpt))
    os.makedirs(out_dir, exist_ok=True)
    # The checkpoint name (best / ep0095 / last) is what identifies the model in every artefact
    # this run writes, so it is resolved up-front rather than at reporting time.
    ckpt_stem = os.path.splitext(os.path.basename(args.student_ckpt))[0]

    ck = torch.load(args.student_ckpt, map_location="cpu")
    num_steps = args.student_steps or int(ck.get("num_steps", 4))
    print(f"[init] student checkpoint: {ckpt_stem}, epoch {ck.get('epoch')}, {num_steps} steps, "
          f"train reward {ck.get('reward_mean')}")

    net = T.load_edm(args.teacher_pkl, device, cache_dir=args.ckpt_dir, edm_repo=args.edm_repo)
    net.eval().requires_grad_(False)

    # ---- evaluation set ---------------------------------------------------------------------
    latents, classes, teacher_u8, split = build_eval_set(args, net)
    n_eval = len(latents)
    if args.fid_only and args.ref != "real":
        raise ValueError("--fid_only needs --ref real (there is no teacher reference without sampling it).")
    if teacher_u8 is None and not args.fid_only:
        fresh_cache = args.teacher_eval_cache or os.path.join(
            out_dir, f"eval_teacher_n{n_eval}_seed{args.eval_seed}.pt")
        if args.skip_teacher and os.path.exists(fresh_cache):
            teacher_u8 = torch.load(fresh_cache, map_location="cpu")["teacher"]
            print(f"[gen] reusing {fresh_cache}")
        else:
            print(f"[gen] teacher, {args.teacher_steps} steps ...")
            teacher_u8 = sample_batched(net, latents, classes, args, device, "teacher")
            torch.save({"teacher": teacher_u8, "classes": classes}, fresh_cache)

    if split == "train_pool":
        print("[warn] These are the SAME pairs the student was trained on. The paired_* numbers "
              "therefore measure fit, not generalisation -- for a generalisation number rerun with "
              "--source fresh. FID/PRDC are less affected but still optimistic.")
    if n_eval < 10000:
        print(f"[warn] FID on {n_eval} images is strongly biased upward and not comparable with "
              "published 50k-sample FIDs. Treat it as a relative number within this study only.")

    # ---- student samples: generated once per (checkpoint, steps, eta, n, split) ---------------
    # Sampling is the expensive part of re-running this script (e.g. to add a metric, or to score
    # the same checkpoint against a different reference), so the uint8 images are cached on disk
    # under a name that fully identifies what produced them.
    # The sample count is deliberately NOT in the filename: one file per (checkpoint, steps, eta,
    # split) that only ever grows. Evaluating at 10k after a 50k run costs nothing; going the other
    # way generates only the missing tail.
    tag = f"{ckpt_stem}_steps{num_steps}_eta{args.student_eta:g}_{split}"
    sample_cache = args.sample_cache or os.path.join(out_dir, f"samples_{tag}.pt")
    sig = eval_signature(latents, classes)

    student_u8, cached, have = None, None, 0
    if os.path.exists(sample_cache) and not args.regen:
        blob = torch.load(sample_cache, map_location="cpu")
        if blob.get("sig") != sig:
            print(f"[gen] {sample_cache} was built from a different eval set "
                  f"(sig {blob.get('sig')} != {sig}) -- regenerating from scratch")
        else:
            cached, have = blob["student"], len(blob["student"])
            if have >= n_eval:
                student_u8 = cached[:n_eval]
                print(f"[gen] reusing {n_eval}/{have} cached student images from {sample_cache} "
                      "(pass --regen to resample)")
            else:
                print(f"[gen] extending {sample_cache}: {have} images on disk, "
                      f"{n_eval - have} to generate")

    if student_u8 is None:
        student = T.copy.deepcopy(net)
        # Detect LoRA from the checkpoint's own keys rather than from a metadata field: older
        # checkpoints predate that field, and the weights can never lie about their own layout.
        lora_names = T.apply_lora_from_state_dict(student, ck["model"], ck.get("lora_alpha", 0))
        if lora_names:
            print(f"[init] rebuilt {len(lora_names)} LoRA adapters "
                  f"(rank {ck['model'][lora_names[0] + '.A'].shape[0]}) before loading")
            student.to(device)
        student.load_state_dict(ck["model"])
        student.eval().requires_grad_(False)
        sigmas = (ck["sigmas"].to(device) if "sigmas" in ck else
                  T.karras_sigmas(num_steps + 1, args.sigma_min, args.sigma_max, args.rho, device, True))
        print(f"[gen] student, {num_steps} steps, eta={args.student_eta}, "
              f"images {have}..{n_eval} ...")
        new = sample_batched(student, latents[have:n_eval], classes[have:n_eval], args, device,
                             "student", sigmas=sigmas, eta=args.student_eta)
        student_u8 = torch.cat([cached, new]) if have else new
        del student, new
        torch.cuda.empty_cache()
        if not args.no_save_samples:
            # Student images only: the teacher's are already on disk, in teacher_cache_in64.pt
            # (--source cache) or eval_teacher_n*.pt (--source fresh), and are never read back
            # from here. Storing them again would double a file that is already ~600MB at 50k.
            torch.save({"student": student_u8, "classes": classes[:n_eval], "sig": sig,
                        "checkpoint": ckpt_stem, "epoch": ck.get("epoch"),
                        "num_steps": num_steps, "student_eta": args.student_eta,
                        "num_images": n_eval, "split": split}, sample_cache)
            print(f"[gen] {n_eval} samples cached to {sample_cache}")

    if args.save_png:
        dump_pngs(student_u8, classes, os.path.join(out_dir, f"png_{tag}"), args.save_png)

    del net
    torch.cuda.empty_cache()

    # ---- reference set ----------------------------------------------------------------------
    if args.ref == "real":
        # Presence check + automatic streaming download. The teacher images above are untouched
        # by this -- they still come from the training cache.
        print(f"[ref] preparing {args.num_real} real ImageNet images ...")
        ref_u8 = ensure_real_images(args, args.num_real)
    else:
        ref_u8 = teacher_u8
        print("[ref] no real data: using the teacher's own samples as the reference. This measures "
              "distance to the TEACHER, not to ImageNet -- label it as such in the paper.")

    results = {"student_ckpt": args.student_ckpt, "checkpoint": ckpt_stem, "epoch": ck.get("epoch"),
               "num_steps": num_steps, "student_eta": args.student_eta,
               "teacher_steps": args.teacher_steps, "num_images": n_eval,
               "split": split, "reference": args.ref, "sample_cache": sample_cache}

    # ---- FID --------------------------------------------------------------------------------
    # Both models are scored against the SAME reference with the SAME sample count, so the two
    # numbers share whatever small-sample bias the setup has and their difference is meaningful
    # even when the absolute values are not comparable with published 50k-sample FIDs.
    print(f"[metric] FID student vs {args.ref} ...")
    results["FID_student"] = compute_fid(ref_u8, student_u8, device, args.fid_batch)
    results["num_real"] = len(ref_u8)

    if args.ref == "real" and not args.fid_only:
        results["real_dir"] = args.real_dir
        print("[metric] FID teacher vs real ...")
        results["FID_teacher"] = compute_fid(ref_u8, teacher_u8, device, args.fid_batch)
        # The part of the degradation caused by distillation rather than by the teacher itself.
        results["FID_gap"] = results["FID_student"] - results["FID_teacher"]
        print(f"[metric] student {results['FID_student']:.3f} | teacher "
              f"{results['FID_teacher']:.3f} | gap {results['FID_gap']:.3f}")

    elif args.ref == "real":
        results["real_dir"] = args.real_dir

    # ---- paired reward terms ------------------------------------------------------------------
    bank = None
    if not args.fid_only:
        print("[metric] paired student-vs-teacher terms ...")
        bank = T.RewardBank(args, device)
        results.update(paired_metrics(bank, student_u8, teacher_u8, classes))

    # ---- PRDC -------------------------------------------------------------------------------
    if bank is not None and "dino" in bank.terms:
        k = min(args.prdc_samples, n_eval)
        print(f"[metric] PRDC on {k} DINOv3 features ...")
        f_ref = dino_features(bank, ref_u8[:k], device)
        f_gen = dino_features(bank, student_u8[:k], device)
        results.update(compute_prdc(f_ref, f_gen, args.prdc_k))

    # ---- class consistency --------------------------------------------------------------------
    if args.classifier and not args.fid_only:
        print(f"[metric] class consistency with {args.classifier} ...")
        results["class_acc_student"] = class_accuracy(args.classifier, student_u8, classes, device)
        results["class_acc_teacher"] = class_accuracy(args.classifier, teacher_u8, classes, device)

    # ---- report -----------------------------------------------------------------------------
    # Everything lands next to the .pt being evaluated, in three forms:
    #   metrics_<ckpt>_..._n<N>_...json  one file per (checkpoint, config) -- the checkpoint name
    #                           AND the sample count are in the filename, so evaluating best.pt on
    #                           1k and on 10k images does not overwrite one result with the other.
    #   eval_log.jsonl          append-only, one line per evaluation, same format as the training
    #                           log.jsonl so both can be read back with the same parser.
    #   eval_results.txt        human-readable, appended, for reading over ssh.
    import datetime
    results["timestamp"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    path = os.path.join(
        out_dir, f"metrics_{ckpt_stem}_steps{num_steps}_eta{args.student_eta:g}"
                 f"_n{n_eval}_{args.ref}_{split}{'_fidonly' if args.fid_only else ''}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)

    log_path = os.path.join(out_dir, "eval_log.jsonl")
    with open(log_path, "a") as f:
        f.write(json.dumps(results) + "\n")

    txt_path = os.path.join(out_dir, "eval_results.txt")
    with open(txt_path, "a") as f:
        f.write(f"\n=== {results['timestamp']} | {ckpt_stem} | epoch {results['epoch']} | "
                f"{num_steps} steps | eta {args.student_eta} | ref={args.ref} | split={split} "
                f"| n={n_eval} ===\n")
        for k, v in results.items():
            f.write(f"  {k}: {v:.6f}\n" if isinstance(v, float) else f"  {k}: {v}\n")

    print("\n=== results ===")
    for k, v in results.items():
        print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"\nwritten to {path}")
    print(f"appended to {log_path} and {txt_path}")


if __name__ == "__main__":
    main()