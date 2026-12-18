"""
evaluate_sd.py -- FID / CLIP / PRDC for the SD v1.5 branch.

SELECTING A CHECKPOINT
    You name a run directory and the FOLDER you want evaluated; the script works out by itself
    whether that folder is a full diffusers pipeline or a LoRA adapter, and loads it accordingly.

        --run_dir <run> --checkpoint best_adapter
        --run_dir <run> --checkpoint adapter_epoch_15
        --run_dir <run> --checkpoint student_model
        --student  <run>/best_adapter          # same thing, one path instead of two

        --run_dir <run> --list_checkpoints     # what is in there, and what kind each one is

    Detection, in order:
        model_index.json present                             -> full pipeline
        adapter_info.json, or a top-level *.bin/*.safetensors -> LoRA adapter
    Nothing else is guessed. A full save never keeps weights at its top level (they sit in unet/,
    vae/, text_encoder/), so the two layouts cannot be confused. If a folder matches neither, the
    script prints what it found and stops rather than evaluating something you did not mean.

    --student_model and --student_lora still work, but they no longer FORCE a mode: the folder's
    contents decide and a mismatch prints a note. So a run that saves its best checkpoint in
    full AND writes per-epoch adapters is evaluated with the same command either way.

THE ADAPTER'S BASE MODEL
    An adapter is a delta; it needs the weights it was trained on. The base is taken from, in
    order: --student_base, then a base-model field in adapter_info.json, then --teacher_model.
    That last fallback is right only while config.pretrained.model == config.student.model. An
    adapter on the wrong base is not an error, it is a silently wrong number -- so the resolved
    base and where it came from are printed at startup and stored in the results JSON.

SAMPLING HYPERPARAMETERS ARE NOT STORED IN A CHECKPOINT
    Step count, guidance scale and eta are inference-time arguments, so both modes are told the
    same thing here and all three are recorded. The one thing a model DIRECTORY does carry is
    the scheduler config: a full student_model/ ships the DDIM config the harness trained with,
    a bare base pipeline may ship PNDM. --scheduler ddim (the default) forces them to agree,
    which is what makes a full checkpoint and an adapter comparable at all.

LoRA WEIGHTS HIDING IN A FULL SAVE
    When use_lora=True the LoRA modules are submodules of the UNet, so pipeline.save_pretrained
    writes their tensors into unet/ under keys containing "_lora.". But from_pretrained rebuilds
    the UNet with the DEFAULT attention processors, which do not own those parameters: diffusers
    logs them as unexpected keys and drops them. A full save of a LoRA run, loaded naively, is
    the BASE model. This script detects that and re-attaches them with a loud warning -- any
    metric computed from such a directory before this fix was the base model's metric.

WHICH CHECKPOINT IS "THE" MODEL
    best_adapter / best_model is the best-reward epoch; student_model is usually the final one.
    Those are different weights, not different formats. Pick one policy for the whole table and
    record it; the checkpoint name goes into every results file so this stays auditable.
"""

import os
import glob
import sys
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
parser.add_argument("--coco_year", type=int, default=2017, choices=[2014, 2017],
                    help="COCO release. val2017 has only 5,000 images, so the standard COCO-30K "
                         "protocol needs 2014 (val2014 has 40,504).")
parser.add_argument("--laion_root", default="laion_dataset", help="Root folder of LAION dataset")
parser.add_argument("--num_images", type=int, default=5000, help="Number of images to evaluate")
parser.add_argument("--teacher_model", default="/media/external20/amirhossein_tighkhorshid/diffusion_distillation/ddpo-pytorch-main/ddpo-pytorch-main/output/distill_clip/teacher_model", help="Teacher model directory")

parser.add_argument("--run_dir", default=None, help="A training run directory.")
parser.add_argument("--checkpoint", default=None,
                    help="Folder name inside --run_dir to evaluate: best_adapter, "
                         "adapter_epoch_15, student_model, ... Its kind is detected from its "
                         "contents.")
parser.add_argument("--student", default=None,
                    help="Full path to the checkpoint folder, instead of --run_dir/--checkpoint.")
parser.add_argument("--student_model", default=None, help="Legacy alias for --student.")
parser.add_argument("--student_lora", default=None, help="Legacy alias for --student.")
parser.add_argument("--list_checkpoints", action="store_true",
                    help="List the evaluatable folders in --run_dir with their kind, then exit.")

parser.add_argument("--student_base", default=None,
                    help="Base pipeline an adapter was trained on. Falls back to adapter_info.json, "
                         "then to --teacher_model.")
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
                    help="Recompute metrics even if a results file for this exact protocol already exists.")
parser.add_argument("--prdc_k", type=int, default=5, help="k for PRDC nearest-neighbour radii")
parser.add_argument("--prdc_samples", type=int, default=5000,
                    help="PRDC builds n x n distance matrices; subsample to this many images.")
parser.add_argument("--out_dir", default=None,
                    help="Where metrics land. Defaults to the checkpoint folder being evaluated.")
parser.add_argument("--image_dir", default=None,
                    help="Override where generated student images are written. Defaults to a "
                         "subfolder of the checkpoint folder.")
parser.add_argument("--tag", default=None,
                    help="Extra string appended to the protocol tag, for evaluations that differ "
                         "in something this script does not otherwise record.")

args = parser.parse_args()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------------------------------------------------------------------------
# Checkpoint detection
#
# A checkpoint folder is identified by what it CONTAINS, not by what it is called, because the
# naming has changed across training scripts (student_model, best_model, best_adapter,
# adapter_epoch_N) while the two on-disk layouts have not:
#
#   full pipeline   model_index.json + unet/ vae/ text_encoder/ ...  (pipeline.save_pretrained)
#   LoRA adapter    adapter_info.json + pytorch_lora_weights.bin     (unet.save_attn_procs)
# --------------------------------------------------------------------------------------------

ADAPTER_INFO = "adapter_info.json"


def adapter_weight_files(path):
    """Top-level weight files. A full save has none: its tensors live in unet/, vae/, etc."""
    return sorted(glob.glob(os.path.join(path, "*.safetensors")) +
                  glob.glob(os.path.join(path, "*.bin")))


def classify_checkpoint(path):
    """-> 'full' | 'adapter' | 'none'"""
    if not os.path.isdir(path):
        return "none"
    if os.path.exists(os.path.join(path, "model_index.json")):
        return "full"
    if os.path.exists(os.path.join(path, ADAPTER_INFO)) or adapter_weight_files(path):
        return "adapter"
    return "none"


def read_adapter_info(path):
    p = os.path.join(path, ADAPTER_INFO)
    if not os.path.exists(p):
        return {}
    try:
        with open(p) as f:
            info = json.load(f)
        return info if isinstance(info, dict) else {}
    except Exception as e:
        print(f"[model] could not read {p}: {e}")
        return {}


def base_from_adapter_info(info):
    """Pull a base-model path out of adapter_info.json, under whichever key it used."""
    for key in ("base_model", "student_model", "pretrained_model", "base", "model",
                "base_model_path", "student_base"):
        v = info.get(key)
        if isinstance(v, str) and v:
            return v, key
    return None, None


def list_checkpoints(run_dir):
    rows = []
    for name in sorted(os.listdir(run_dir)):
        p = os.path.join(run_dir, name)
        if not os.path.isdir(p):
            continue
        kind = classify_checkpoint(p)
        if kind != "none":
            rows.append((name, kind, read_adapter_info(p) if kind == "adapter" else {}))
    return rows


if args.list_checkpoints:
    if not args.run_dir:
        parser.error("--list_checkpoints needs --run_dir")
    rows = list_checkpoints(args.run_dir)
    if not rows:
        print(f"no evaluatable checkpoint folders in {args.run_dir}")
        sys.exit(1)
    print(f"{'folder':<28} {'kind':<9} adapter_info")
    print("-" * 90)
    for name, kind, info in rows:
        extra = ", ".join(f"{k}={v}" for k, v in list(info.items())[:4]) if info else ""
        print(f"{name:<28} {kind:<9} {extra}")
    sys.exit(0)

# ---- resolve which folder to evaluate -------------------------------------------------------

_requested, _hint = None, None
if args.checkpoint:
    if not args.run_dir:
        parser.error("--checkpoint needs --run_dir")
    _requested = os.path.join(args.run_dir, args.checkpoint)
elif args.student:
    _requested = args.student
elif args.student_lora:
    _requested, _hint = args.student_lora, "adapter"
elif args.student_model:
    _requested, _hint = args.student_model, "full"
else:
    parser.error("give --run_dir with --checkpoint, or --student, or one of the legacy "
                 "--student_model / --student_lora")

STUDENT_PATH = os.path.abspath(_requested.rstrip("/"))
CHECKPOINT_NAME = os.path.basename(STUDENT_PATH)
KIND = classify_checkpoint(STUDENT_PATH)

if KIND == "none":
    print(f"[model] {STUDENT_PATH} is neither a full pipeline nor a LoRA adapter.")
    if os.path.isdir(STUDENT_PATH):
        entries = sorted(os.listdir(STUDENT_PATH))[:20]
        print(f"        it contains: {entries if entries else '(empty)'}")
        print("        expected model_index.json (full save), or adapter_info.json / "
              "pytorch_lora_weights.bin (adapter).")
    else:
        print("        the path does not exist.")
    parent = os.path.dirname(STUDENT_PATH)
    if os.path.isdir(parent):
        rows = list_checkpoints(parent)
        if rows:
            print(f"        available in {parent}: " +
                  ", ".join(f"{n} ({k})" for n, k, _ in rows))
    sys.exit(1)

if _hint and _hint != KIND:
    passed_as = "--student_lora" if _hint == "adapter" else "--student_model"
    print(f"[model] note: passed as {passed_as}, but {CHECKPOINT_NAME}/ is a {KIND} save. "
          f"Going with what is on disk.")

ADAPTER_INFO_DATA = read_adapter_info(STUDENT_PATH) if KIND == "adapter" else {}

if KIND == "adapter":
    base, src = args.student_base, "--student_base"
    if not base:
        base, key = base_from_adapter_info(ADAPTER_INFO_DATA)
        src = f"{ADAPTER_INFO} [{key}]" if base else None
    if not base:
        base, src = args.teacher_model, "--teacher_model (fallback)"
    STUDENT_SPEC = {"mode": "adapter", "base": base, "lora": STUDENT_PATH, "root": STUDENT_PATH}
    BASE_SOURCE = src
else:
    STUDENT_SPEC = {"mode": "full", "base": STUDENT_PATH, "lora": None, "root": STUDENT_PATH}
    BASE_SOURCE = None

TEACHER_MODEL = args.teacher_model
TEACHER_SPEC = {"mode": "full", "base": TEACHER_MODEL, "lora": None, "root": TEACHER_MODEL}

print(f"[model] checkpoint : {CHECKPOINT_NAME}  ({STUDENT_PATH})")
print(f"[model] kind       : {KIND}")
if KIND == "adapter":
    print(f"[model] base       : {STUDENT_SPEC['base']}   <- {BASE_SOURCE}")
    print(f"[model] lora_scale : {args.lora_scale}")
    if ADAPTER_INFO_DATA:
        print(f"[model] adapter_info: {ADAPTER_INFO_DATA}")
    if BASE_SOURCE.startswith("--teacher_model"):
        print("[model] the base fell back to the teacher snapshot -- correct only while "
              "config.pretrained.model == config.student.model.")

# The original 5k/COCO-2017 folder names are kept so existing images are still reused; any other
# protocol gets its own folder, because generation resumes from whatever PNGs are already there and
# images made for different prompts must never be mixed in.
_YEAR_SUFFIX = "" if (args.dataset != "coco" or args.coco_year == 2017) else str(args.coco_year)
TEACHER_DIR = os.path.join(
    TEACHER_MODEL, f"evaluation_images_teacher{args.num_images}_{args.dataset}{_YEAR_SUFFIX}")
STUDENT_DIR = args.image_dir or os.path.join(
    STUDENT_SPEC["root"], f"evaluation_images_student{args.num_images}_{args.dataset}{_YEAR_SUFFIX}"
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
    (`...attn1.processor.to_q_lora.down.weight`), so the recovered sub-dictionary can go straight
    to load_attn_procs. Returns the number of tensors restored.
    """
    sd = _read_unet_state_dict(model_dir)
    if not sd:
        return 0
    lora_sd = {k: v for k, v in sd.items() if "_lora." in k}
    if not lora_sd:
        return 0
    print(f"[model] !! {len(lora_sd)} LoRA tensors found inside {model_dir}/unet that "
          f"from_pretrained would have discarded. Re-attaching them. Any metric computed from "
          f"this directory WITHOUT this fix was the base model, not the student.")
    pipe.unet.load_attn_procs(lora_sd)
    return len(lora_sd)


def _load_adapter(pipe, path):
    """load_attn_procs, naming the weight file explicitly if it cannot be inferred."""
    try:
        pipe.unet.load_attn_procs(path)
    except Exception as first:
        files = adapter_weight_files(path)
        if not files:
            raise RuntimeError(f"no adapter weight file in {path}") from first
        weight_name = os.path.basename(files[0])
        print(f"[model] load_attn_procs('{path}') failed ({type(first).__name__}); "
              f"retrying with weight_name={weight_name}")
        pipe.unet.load_attn_procs(path, weight_name=weight_name)

    n = sum(1 for name, _ in pipe.unet.named_parameters() if "_lora." in name)
    if n == 0:
        raise RuntimeError(
            f"{path} loaded without attaching any LoRA parameters -- the file is probably not an "
            f"attn-procs checkpoint. Refusing to evaluate the base model by accident.")
    print(f"[model] adapter attached: {n} LoRA tensors")


def build_pipeline(spec):
    pipe = StableDiffusionPipeline.from_pretrained(
        spec["base"], torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False
    )

    if spec["mode"] == "adapter":
        _load_adapter(pipe, spec["lora"])
        # load_attn_procs builds the adapter in fp32; leaving it mixed with an fp16 UNet raises a
        # dtype error on the first attention call.
        pipe.unet.to(dtype=torch.float16)
    else:
        if _rescue_lora_from_full_save(pipe, spec["base"]):
            pipe.unet.to(dtype=torch.float16)

    if args.scheduler == "ddim":
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    print(f"[model] scheduler  : {type(pipe.scheduler).__name__}")

    pipe = pipe.to(DEVICE)
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_vae_slicing()
    return pipe


# --------------------
# Results IO
#
# Every evaluation writes three things next to the checkpoint being evaluated:
#   metrics_<model>_<protocol>.json  one file per (model, protocol); the protocol is in the
#                                    filename, so two checkpoints or two splits never overwrite
#                                    one another.
#   eval_log.jsonl                   append-only, one line per evaluation.
#   eval_results.txt                 human-readable, appended.
# The per-protocol JSON is what makes --force meaningful: without it, a rerun is skipped.
#
# The checkpoint name is part of the tag for every folder EXCEPT student_model, whose tag is left
# as it was so metrics computed by earlier versions of this script still match and are not
# needlessly recomputed.
# --------------------

def protocol_tag(model_name, num_steps):
    tag = (f"{model_name.lower()}_{args.dataset}_{args.split}_n{args.num_images}"
           f"_steps{num_steps}")
    if model_name.lower() == "student" and CHECKPOINT_NAME != "student_model":
        tag += f"_{CHECKPOINT_NAME}"
    if args.tag:
        tag += f"_{args.tag}"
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
        "checkpoint": CHECKPOINT_NAME,
        "checkpoint_path": STUDENT_PATH,
        "checkpoint_kind": KIND,
        "student_base": STUDENT_SPEC["base"],
        "base_source": BASE_SOURCE,
        "lora_scale": args.lora_scale if KIND == "adapter" else None,
        "adapter_info": ADAPTER_INFO_DATA or None,
        "timestamp": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })

    path = results_path(out_dir, model_name, num_steps)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)

    with open(os.path.join(out_dir, "eval_log.jsonl"), "a") as f:
        f.write(json.dumps(results) + "\n")

    with open(os.path.join(out_dir, "eval_results.txt"), "a") as f:
        f.write(f"\n=== {results['timestamp']} | {model_name} | {args.dataset}/{args.split} "
                f"| n={args.num_images} | {num_steps} steps | {CHECKPOINT_NAME} ({KIND}) ===\n")
        for k, v in results.items():
            f.write(f"  {k}: {v:.6f}\n" if isinstance(v, float) else f"  {k}: {v}\n")

    print(f"\nwritten to {path}")
    print(f"appended to {os.path.join(out_dir, 'eval_log.jsonl')} and eval_results.txt")
    return results


# --------------------
# Dataset Loading (unchanged)
# --------------------
def load_coco_data(root, split, num_images, year=2017):
    ann_file = os.path.join(root, "annotations", f"captions_{split}{year}.json")
    img_dir = os.path.join(root, f"{split}{year}")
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
    prompts, gt_images = load_coco_data(args.coco_root, args.split, args.num_images, args.coco_year)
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
    if spec["mode"] == "adapter" and args.lora_scale != 1.0:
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
    args.cache_dir, f"realfeats_{args.dataset}{_YEAR_SUFFIX}_{args.split}_{args.num_images}.npz"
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