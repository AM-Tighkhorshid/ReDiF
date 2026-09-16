"""
evaluate_sd.py -- FID / CLIP / PRDC for the SD v1.5 branch.

WHAT CHANGED relative to the previous version
    1. The student can now be either a FULL diffusers directory (as before) or a LoRA ADAPTER
       loaded onto a base pipeline:

           # full model, exactly as before
           --student_model  <run>/student_model

           # LoRA adapter only (preferred: the adapter is what was actually trained)
           --student_lora   <run>/best_model
           --student_base   <base pipeline the adapter was trained on>

       --student_base defaults to --teacher_model, which is correct ONLY IF
       config.pretrained.model and config.student.model are the same snapshot. They are in
       config/distill_clip.py as shipped; if you ever point them at different checkpoints, pass
       --student_base explicitly. An adapter loaded onto the wrong base is not an error, it is a
       silently wrong number.

    2. Sampling hyperparameters are now explicit arguments and are written into the results file:
       --guidance_scale (previously left at the pipeline default of 7.5 and never recorded),
       --eta, --gen_seed. The defaults reproduce the old behaviour exactly, so previously
       computed metrics remain comparable.

       These are INFERENCE-time settings. Nothing about the step count or the guidance scale is
       stored in a LoRA adapter, so the two modes are told the same thing here. The one thing
       that IS stored in the model directory is the scheduler config, which is why --scheduler
       exists: a full student_model/ carries the DDIM config the harness trained with, while a
       bare base pipeline may carry PNDM. Forcing DDIM makes the two modes comparable.

    3. --gen_seed gives every image a deterministic per-index generator, so the teacher and the
       student see the same initial noise for the same prompt -- the same pairing the training
       script enforces via sample_shared_initial_latent().

    4. If a FULL model directory contains LoRA weights inside unet/ (see the warning printed at
       load time), they are re-attached instead of being silently dropped. See the module note
       "LoRA weights in a full save" below.

LoRA weights in a full save
    train_baselines_coco.py saves best_model with save_attn_procs (adapter only) and
    student_model with pipeline.save_pretrained (everything). When use_lora=True, the LoRA
    modules are submodules of the UNet, so save_pretrained writes their tensors into
    unet/diffusion_pytorch_model.safetensors under keys containing "_lora.". But
    StableDiffusionPipeline.from_pretrained rebuilds the UNet with the DEFAULT attention
    processors, which do not own those parameters -- diffusers reports them as unexpected keys
    (a log line, not an exception) and drops them. A student_model/ evaluated naively is then
    the BASE model, and its metrics are the teacher's architecture with none of the training.
    This script detects that case and re-attaches the weights. Run inspect_checkpoints.py to see
    which of your runs are affected.

best_model and student_model are NOT the same weights
    best_model is the epoch with the best eval reward; student_model is the final epoch. Choosing
    per-row whichever one loads cleanly would mix two checkpoint-selection rules inside one
    table. Pick one policy for the whole table and record it.
"""

import os
import json
import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler
from tqdm import tqdm
from PIL import Image
from torchmetrics.image.fid import FrechetInceptionDistance
from transformers import CLIPProcessor, CLIPModel
import torchvision.transforms as T
import torch.nn.functional as F
import numpy as np
import argparse
from torch.utils.data import Dataset, DataLoader

# --------------------
# Args
# --------------------
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", choices=["coco", "laion"], default="coco", help="Dataset type to evaluate on")
parser.add_argument("--split", choices=["val", "test"], default="val", help="Dataset split to evaluate on")
parser.add_argument("--coco_root", default="coco_dataset", help="Root folder of COCO dataset")
parser.add_argument("--laion_root", default="laion_dataset", help="Root folder of LAION dataset")
parser.add_argument("--num_images", type=int, default=5000, help="Number of images to evaluate")
parser.add_argument("--teacher_model", default="/media/external20/amirhossein_tighkhorshid/diffusion_distillation/ddpo-pytorch-main/ddpo-pytorch-main/output/distill_clip/teacher_model", help="Teacher model directory")
parser.add_argument("--student_model", default=None,
                    help="Student as a FULL diffusers directory. Mutually exclusive with --student_lora.")
parser.add_argument("--student_lora", default=None,
                    help="Student as a LoRA adapter directory (e.g. <run>/best_model), loaded onto "
                         "--student_base. Takes precedence over --student_model.")
parser.add_argument("--student_base", default=None,
                    help="Base pipeline the adapter was trained on. Defaults to --teacher_model, "
                         "which is right only if config.pretrained.model == config.student.model.")
parser.add_argument("--lora_scale", type=float, default=1.0,
                    help="Adapter strength at inference. 1.0 is how it was trained; anything else "
                         "is a different model and must be reported as such.")
parser.add_argument("--teacher_steps", type=int, default=50, help="Teacher diffusion steps")
parser.add_argument("--student_steps", type=int, default=5, help="Student diffusion steps")
parser.add_argument("--guidance_scale", type=float, default=7.5,
                    help="CFG scale for BOTH models. Must match config.sample.guidance_scale used "
                         "in training. 7.5 is the pipeline default the old script used implicitly.")
parser.add_argument("--eta", type=float, default=0.0, help="DDIM eta.")
parser.add_argument("--gen_seed", type=int, default=0,
                    help="Base seed; image i uses gen_seed+i, so teacher and student share noise.")
parser.add_argument("--scheduler", choices=["keep", "ddim"], default="ddim",
                    help="'ddim' forces DDIMScheduler on both models, matching the training "
                         "harness. 'keep' uses whatever each directory ships with.")
parser.add_argument("--batch_size", type=int, default=32, help="Batch size for metrics calculation")
parser.add_argument("--gen_bs", type=int, default=24, help="Batch size for image generation")
parser.add_argument("--skip_teacher", action="store_true", help="Skip teacher generation and evaluation (run it once, then reuse)")
parser.add_argument("--cache_dir", default="/tmp", help="Where to cache real-image / text CLIP features")
parser.add_argument("--force", action="store_true",
                    help="Recompute metrics even if a results file for this exact protocol already "
                         "exists. Without it, an already-evaluated (model, dataset, split, "
                         "num_images, steps) combination is loaded from disk instead of rerun.")
parser.add_argument("--prdc_k", type=int, default=5, help="k for PRDC nearest-neighbour radii")
parser.add_argument("--prdc_samples", type=int, default=5000,
                    help="PRDC builds n x n distance matrices; subsample to this many images.")
parser.add_argument("--out_dir", default=None,
                    help="Where metrics land. Defaults to the student root being evaluated.")
parser.add_argument("--image_dir", default=None,
                    help="Override where generated student images are written. Defaults to a "
                         "subfolder of the student root.")

args = parser.parse_args()

if not args.student_lora and not args.student_model:
    parser.error("one of --student_model or --student_lora is required")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------
# Which student, and how to build it
#
# A "spec" is everything needed to instantiate one pipeline. The teacher is always a full
# directory; the student is full or adapter. Everything downstream (image folders, results
# paths, protocol tags) keys off spec["root"], so the two modes never write into each other's
# files -- a LoRA run and a full run of the same experiment can coexist.
# --------------------

TEACHER_MODEL = args.teacher_model

if args.student_lora:
    STUDENT_SPEC = {
        "mode": "lora",
        "base": args.student_base or args.teacher_model,
        "lora": os.path.abspath(args.student_lora),
        "root": os.path.abspath(args.student_lora),
    }
    if args.student_base is None:
        print("[model] --student_base not given; using the teacher snapshot as the adapter's base. "
              "Correct only if config.pretrained.model == config.student.model.")
    if args.student_model:
        print("[model] --student_model ignored because --student_lora was given.")
else:
    STUDENT_SPEC = {
        "mode": "full",
        "base": os.path.abspath(args.student_model),
        "lora": None,
        "root": os.path.abspath(args.student_model),
    }

TEACHER_SPEC = {"mode": "full", "base": TEACHER_MODEL, "lora": None, "root": TEACHER_MODEL}

print(f"[model] student mode : {STUDENT_SPEC['mode']}")
print(f"[model] student base : {STUDENT_SPEC['base']}")
if STUDENT_SPEC["lora"]:
    print(f"[model] adapter      : {STUDENT_SPEC['lora']}  (scale {args.lora_scale})")

TEACHER_DIR = os.path.join(TEACHER_MODEL, "evaluation_images_teacher5000_" + args.dataset)
STUDENT_DIR = args.image_dir or os.path.join(
    STUDENT_SPEC["root"], "evaluation_images_student5000_" + args.dataset
)
os.makedirs(TEACHER_DIR, exist_ok=True)
os.makedirs(STUDENT_DIR, exist_ok=True)

# --------------------
# Pipeline construction
# --------------------

def _read_unet_state_dict(model_dir):
    """Load unet/ weights from a diffusers directory, whichever serialization it used."""
    unet_dir = os.path.join(model_dir, "unet")
    st = os.path.join(unet_dir, "diffusion_pytorch_model.safetensors")
    bn = os.path.join(unet_dir, "diffusion_pytorch_model.bin")
    if os.path.exists(st):
        from safetensors.torch import load_file
        return load_file(st)
    if os.path.exists(bn):
        return torch.load(bn, map_location="cpu")
    return None


def _rescue_lora_from_full_save(pipe, model_dir):
    """Re-attach LoRA tensors that a full save wrote but from_pretrained dropped.

    save_attn_procs and pipeline.save_pretrained produce the SAME key names for these tensors
    (`...attn1.processor.to_q_lora.down.weight`), so the recovered sub-dictionary can be handed
    straight to load_attn_procs. Returns the number of tensors restored.
    """
    sd = _read_unet_state_dict(model_dir)
    if not sd:
        return 0
    lora_sd = {k: v for k, v in sd.items() if "_lora." in k}
    if not lora_sd:
        return 0
    print(f"[model] !! {len(lora_sd)} LoRA tensors found inside {model_dir}/unet that "
          f"from_pretrained would have discarded. Re-attaching them. Metrics computed WITHOUT "
          f"this fix were the base model, not the student.")
    pipe.unet.load_attn_procs(lora_sd)
    return len(lora_sd)


def build_pipeline(spec):
    pipe = StableDiffusionPipeline.from_pretrained(
        spec["base"], torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False
    )

    if spec["mode"] == "lora":
        pipe.unet.load_attn_procs(spec["lora"])
        # load_attn_procs builds the adapter in fp32; leaving it mixed with an fp16 UNet raises
        # a dtype error on the first attention call.
        pipe.unet.to(dtype=torch.float16)
        n = sum(1 for n_, _ in pipe.unet.named_parameters() if "_lora." in n_)
        if n == 0:
            raise RuntimeError(f"No LoRA parameters present after loading {spec['lora']}")
        print(f"[model] adapter loaded: {n} LoRA tensors")
    else:
        if _rescue_lora_from_full_save(pipe, spec["base"]):
            pipe.unet.to(dtype=torch.float16)

    if args.scheduler == "ddim":
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    print(f"[model] scheduler: {type(pipe.scheduler).__name__}")

    pipe = pipe.to(DEVICE)
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_vae_slicing()
    return pipe


# --------------------
# Results IO
#
# Every evaluation writes three things next to the model being evaluated:
#   metrics_<model>_<protocol>.json  one file per (model, protocol) -- the protocol is in the
#                                    filename, so evaluating two checkpoints or two splits no
#                                    longer overwrites one with the other.
#   eval_log.jsonl                   append-only, one line per evaluation.
#   eval_results.txt                 human-readable, appended.
# The per-protocol JSON is also what makes --force meaningful: without it, a rerun is skipped.
# --------------------

def protocol_tag(model_name, num_steps):
    """Identity of an evaluation: same tag => same numbers, so it can be skipped on a rerun."""
    tag = (f"{model_name.lower()}_{args.dataset}_{args.split}_n{args.num_images}"
           f"_steps{num_steps}")
    if model_name.lower() == "student" and STUDENT_SPEC["mode"] == "lora":
        tag += "_lora"
    return tag


def results_path(out_dir, model_name, num_steps):
    return os.path.join(out_dir, f"metrics_{protocol_tag(model_name, num_steps)}.json")


def load_cached_results(out_dir, model_name, num_steps):
    path = results_path(out_dir, model_name, num_steps)
    if args.force or not os.path.exists(path):
        return None
    with open(path) as f:
        cached = json.load(f)
    print(f"\n--- {model_name}: reusing {path} (pass --force to recompute) ---")
    for k, v in cached.items():
        print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")
    return cached


def save_results(out_dir, model_name, num_steps, results):
    import datetime as _dt
    os.makedirs(out_dir, exist_ok=True)
    results = dict(results)
    results.update({
        "model": model_name,
        "dataset": args.dataset,
        "split": args.split,
        "num_images": args.num_images,
        "num_steps": num_steps,
        "guidance_scale": args.guidance_scale,
        "eta": args.eta,
        "gen_seed": args.gen_seed,
        "scheduler": args.scheduler,
        "prdc_k": args.prdc_k,
        "prdc_samples": args.prdc_samples,
        "teacher_model": args.teacher_model,
        "student_mode": STUDENT_SPEC["mode"],
        "student_base": STUDENT_SPEC["base"],
        "student_lora": STUDENT_SPEC["lora"],
        "lora_scale": args.lora_scale if STUDENT_SPEC["mode"] == "lora" else None,
        "timestamp": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })

    path = results_path(out_dir, model_name, num_steps)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)

    with open(os.path.join(out_dir, "eval_log.jsonl"), "a") as f:
        f.write(json.dumps(results) + "\n")

    with open(os.path.join(out_dir, "eval_results.txt"), "a") as f:
        f.write(f"\n=== {results['timestamp']} | {model_name} | {args.dataset}/{args.split} "
                f"| n={args.num_images} | {num_steps} steps | {results['student_mode']} ===\n")
        for k, v in results.items():
            f.write(f"  {k}: {v:.6f}\n" if isinstance(v, float) else f"  {k}: {v}\n")

    print(f"\nwritten to {path}")
    print(f"appended to {os.path.join(out_dir, 'eval_log.jsonl')} and eval_results.txt")
    return results


# --------------------
# Dataset Loading (unchanged)
# --------------------
def load_coco_data(root, split, num_images):
    ann_file = os.path.join(root, "annotations", f"captions_{split}2017.json")
    img_dir = os.path.join(root, f"{split}2017")
    with open(ann_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    id_to_file = {img["id"]: img["file_name"] for img in data["images"]}
    seen = set()
    prompts, gt_images = [], []
    for ann in data["annotations"]:
        img_id = ann["image_id"]
        if img_id in seen: continue
        seen.add(img_id)
        caption, file_name = ann["caption"], id_to_file[img_id]
        img_path = os.path.join(img_dir, file_name)
        if os.path.exists(img_path):
            prompts.append(caption)
            gt_images.append(img_path)
        if len(prompts) >= num_images: break
    return prompts, gt_images

def load_laion_data(root, split, num_images):
    ann_file = os.path.join(root, f"captions_{split}.json")
    img_dir = os.path.join(root, "images", f"{split}")
    with open(ann_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    prompts, gt_images = [], []
    for entry in data:
        caption, file_name = entry.get("caption"), entry.get("file_name")
        img_path = os.path.join(img_dir, file_name)
        if not os.path.exists(img_path) or not caption or len(caption.strip()) < 3: continue
        prompts.append(caption.strip())
        gt_images.append(img_path)
        if len(prompts) >= num_images: break
    return prompts, gt_images

if args.dataset == "coco":
    prompts, gt_images = load_coco_data(args.coco_root, args.split, args.num_images)
elif args.dataset == "laion":
    prompts, gt_images = load_laion_data(args.laion_root, args.split, args.num_images)

if len(prompts) < args.num_images:
    raise RuntimeError(f"Found only {len(prompts)} valid images; need {args.num_images}")

# --------------------
# Generation
# --------------------
def generate_images(spec, prompts, out_dir, num_steps, gen_bs=args.gen_bs):
    existing_pngs = sorted([f for f in os.listdir(out_dir) if f.endswith(".png")])
    if len(existing_pngs) >= len(prompts):
        print(f"Skipping generation for {spec['root']}, found {len(existing_pngs)} images.")
        return

    # Resume from where a previous run stopped (assumes contiguous 0000..N naming)
    start = len(existing_pngs)

    pipe = build_pipeline(spec)

    extra = {}
    if spec["mode"] == "lora" and args.lora_scale != 1.0:
        extra["cross_attention_kwargs"] = {"scale": args.lora_scale}

    with torch.inference_mode():
        # Batched generation: feeding a list of prompts saturates the GPU far better than one
        # prompt at a time.
        for i in tqdm(range(start, len(prompts), gen_bs), desc=f"Generate {os.path.basename(spec['root'])}"):
            chunk = prompts[i:i + gen_bs]
            # One generator per IMAGE INDEX, not per batch: image i gets the same initial noise
            # for the teacher and for every student, and stays stable if gen_bs changes.
            gens = [torch.Generator(device=DEVICE).manual_seed(args.gen_seed + i + j)
                    for j in range(len(chunk))]
            imgs = pipe(chunk,
                        num_inference_steps=num_steps,
                        guidance_scale=args.guidance_scale,
                        eta=args.eta,
                        generator=gens,
                        **extra).images
            for j, img in enumerate(imgs):
                img.save(os.path.join(out_dir, f"{i + j:04}.png"))

    del pipe
    torch.cuda.empty_cache()

# Teacher outputs are identical across all student runs, so generate them once
if not args.skip_teacher:
    generate_images(TEACHER_SPEC, prompts, TEACHER_DIR, args.teacher_steps)
generate_images(STUDENT_SPEC, prompts, STUDENT_DIR, args.student_steps)

# --------------------
# Metrics & Dataloaders
# --------------------

class ImagePathDataset(Dataset):
    def __init__(self, paths, transform=None):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        im = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            im = self.transform(im)
        return im

fid_transform = T.Compose([
    T.Resize((299, 299)),
    T.ToTensor(),
    T.Lambda(lambda x: (x * 255).to(torch.uint8))
])

clip_transform = T.Compose([
    T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
])

clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(DEVICE).eval()
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)

@torch.inference_mode()
def extract_clip_features_batched(image_paths, batch_size=args.batch_size):
    dataset = ImagePathDataset(image_paths, transform=clip_transform)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=4, pin_memory=True)

    features = []
    for batch in tqdm(loader, desc="Extracting CLIP Image Features"):
        batch = batch.to(DEVICE)
        feat = clip_model.get_image_features(batch)
        feat = F.normalize(feat, dim=-1)
        features.append(feat.cpu().numpy())

    return np.concatenate(features, axis=0)

@torch.inference_mode()
def extract_text_features_batched(prompts, batch_size=args.batch_size):
    tokenizer = clip_processor.tokenizer
    features = []

    for i in tqdm(range(0, len(prompts), batch_size), desc="Extracting CLIP Text Features"):
        batch_prompts = prompts[i:i+batch_size]
        encodings = tokenizer(
            batch_prompts, padding="max_length", truncation=True, max_length=77, return_tensors="pt"
        )
        for key in encodings:
            encodings[key] = encodings[key][:, :77].to(DEVICE)

        feat = clip_model.get_text_features(**encodings)
        feat = F.normalize(feat, dim=-1)
        features.append(feat.cpu().numpy())

    return np.concatenate(features, axis=0)

def pairwise_distances_np(a, b):
    a2 = np.sum(a * a, axis=1).reshape(-1, 1)
    b2 = np.sum(b * b, axis=1).reshape(1, -1)
    d2 = np.maximum(a2 + b2 - 2.0 * np.dot(a, b.T), 0.0)
    return np.sqrt(d2)

def compute_prdc(real_features, fake_features, nearest_k=5):
    d_rr = pairwise_distances_np(real_features, real_features)
    d_ff = pairwise_distances_np(fake_features, fake_features)
    rk = np.sort(d_rr, axis=1)[:, nearest_k]
    fk = np.sort(d_ff, axis=1)[:, nearest_k]
    d_fr = pairwise_distances_np(fake_features, real_features)
    d_rf = pairwise_distances_np(real_features, fake_features)

    nearest_real_idx = np.argmin(d_fr, axis=1)
    nearest_real_dist = d_fr.min(axis=1)
    precision = (nearest_real_dist <= rk[nearest_real_idx]).mean()

    nearest_fake_idx = np.argmin(d_rf, axis=1)
    nearest_fake_dist = d_rf.min(axis=1)
    recall = (nearest_fake_dist <= fk[nearest_fake_idx]).mean()

    density = ((d_fr.T <= rk.reshape(-1, 1)).sum(axis=1) / float(nearest_k)).mean()
    coverage = ((d_fr.T <= rk.reshape(-1, 1)).sum(axis=1) > 0).mean()
    return dict(precision=float(precision), recall=float(recall), density=float(density), coverage=float(coverage))

_FID_REAL_STATE = {}


@torch.inference_mode()
def _fid_with_real(gt_paths, batch_size):
    """A FrechetInceptionDistance whose REAL side is already accumulated."""
    key = (tuple(gt_paths[:3]), len(gt_paths), batch_size)
    if key not in _FID_REAL_STATE:
        fid = FrechetInceptionDistance().to(DEVICE)
        loader = DataLoader(ImagePathDataset(gt_paths, transform=fid_transform),
                            batch_size=batch_size, num_workers=4, pin_memory=True)
        for batch in tqdm(loader, desc="FID - Processing Real (once)"):
            fid.update(batch.to(DEVICE), real=True)
        _FID_REAL_STATE[key] = {
            "real_features_sum": fid.real_features_sum.clone(),
            "real_features_cov_sum": fid.real_features_cov_sum.clone(),
            "real_features_num_samples": fid.real_features_num_samples.clone(),
        }
    fid = FrechetInceptionDistance().to(DEVICE)
    for k, v in _FID_REAL_STATE[key].items():
        setattr(fid, k, v.clone().to(DEVICE))
    return fid


@torch.inference_mode()
def compute_fid_batched(gt_paths, gen_paths, batch_size=args.batch_size):
    fid = _fid_with_real(gt_paths, batch_size)

    fake_dataset = ImagePathDataset(gen_paths, transform=fid_transform)
    fake_loader = DataLoader(fake_dataset, batch_size=batch_size, num_workers=4, pin_memory=True)
    for batch in tqdm(fake_loader, desc="FID - Processing Fake"):
        fid.update(batch.to(DEVICE), real=False)

    return float(fid.compute())

def evaluate_model(model_name, gen_folder, prompts, gt_paths, real_img_feats, text_feats,
                   out_dir, num_steps):
    cached = load_cached_results(out_dir, model_name, num_steps)
    if cached is not None:
        return cached

    gen_files = sorted([os.path.join(gen_folder, f) for f in os.listdir(gen_folder) if f.endswith(".png")])[:len(prompts)]

    results = {}
    print(f"\n--- Evaluating {model_name} ---")

    results["FID"] = compute_fid_batched(gt_paths, gen_files)

    fake_img_feats = extract_clip_features_batched(gen_files)

    sims = (fake_img_feats * text_feats).sum(axis=1)
    sims01 = (sims + 1.0) / 2.0
    results["CLIP_score"] = float(sims01.mean())

    k = min(args.prdc_samples, len(fake_img_feats), len(real_img_feats))
    print(f"Computing PRDC on {k} samples (this may take a moment)...")
    prdc_metrics = compute_prdc(real_img_feats[:k], fake_img_feats[:k], nearest_k=args.prdc_k)
    results.update(prdc_metrics)
    results["num_images_evaluated"] = len(gen_files)

    print(f"\nResults for {model_name}:")
    for k_, v in results.items():
        print(f"  {k_}: {v:.6f}" if isinstance(v, float) else f"  {k_}: {v}")

    return save_results(out_dir, model_name, num_steps, results)

# --- Shared features ---
os.makedirs(args.cache_dir, exist_ok=True)
cache_path = os.path.join(
    args.cache_dir, f"realfeats_{args.dataset}_{args.split}_{args.num_images}.npz"
)
if os.path.exists(cache_path):
    print(f"\nLoading cached global features from {cache_path}")
    cached = np.load(cache_path)
    global_text_feats, global_real_feats = cached["text"], cached["real"]
else:
    print("\nExtracting Global Features (Real Images & Texts)...")
    global_text_feats = extract_text_features_batched(prompts)
    global_real_feats = extract_clip_features_batched(gt_images)
    np.savez(cache_path, text=global_text_feats, real=global_real_feats)

# --- Evaluation ---
all_results = {}
if not args.skip_teacher:
    all_results["Teacher"] = evaluate_model(
        "Teacher", TEACHER_DIR, prompts, gt_images, global_real_feats, global_text_feats,
        args.out_dir or TEACHER_MODEL, args.teacher_steps)
all_results["Student"] = evaluate_model(
    "Student", STUDENT_DIR, prompts, gt_images, global_real_feats, global_text_feats,
    args.out_dir or STUDENT_SPEC["root"], args.student_steps)

if "Teacher" in all_results and "Student" in all_results:
    gap = all_results["Student"]["FID"] - all_results["Teacher"]["FID"]
    print(f"\n=== FID: student {all_results['Student']['FID']:.3f} | "
          f"teacher {all_results['Teacher']['FID']:.3f} | gap {gap:+.3f} ===")
    with open(os.path.join(args.out_dir or STUDENT_SPEC["root"], "eval_results.txt"), "a") as f:
        f.write(f"  FID_gap (student - teacher): {gap}\n")