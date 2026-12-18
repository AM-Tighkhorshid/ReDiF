"""
ddpo_pytorch/pref_common.py - shared plumbing for the preference-injection
experiments:

    scripts/train_ppo_coco_pref.py   teacher -> student distillation + preferences
    scripts/train_rl_teacher_pref.py RL fine-tuning of the teacher itself (no distillation)

Nothing here changes WHAT is trained. It exists so that both scripts
  (1) see exactly the same rollout prompts and initial noise as the original
      scripts/train_ppo_coco.py at every (epoch, minibatch),
  (2) produce the same fixed-seed evaluation images every epoch, and
  (3) additionally measure the preference metrics ON those fixed-seed eval images,
      so "how the preference is injected during training" is a curve over one
      fixed set of images instead of over a different random batch every epoch.
"""

import contextlib
import json
import os
import random
from collections import defaultdict

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Reward-set parsing / naming
# ---------------------------------------------------------------------------

def parse_reward_sets(spec: str):
    """'clip,warm:0.1;clip,cool:0.1'  ->  [['clip','warm:0.1'], ['clip','cool:0.1']]"""
    sets = []
    for chunk in spec.split(";"):
        items = [x.strip() for x in chunk.split(",") if x.strip()]
        if items:
            sets.append(items)
    return sets


def reward_tag(reward_types):
    """Directory-safe tag. ':' is legal on Linux but breaks Windows/rsync/scp."""
    return "_".join(r.replace(":", "-") for r in reward_types)


# ---------------------------------------------------------------------------
# Prompt RNG isolation
# ---------------------------------------------------------------------------

class IsolatedPythonRandom:
    """Gives prompt sampling a PRIVATE copy of the python `random` stream.

    The original script samples prompts with the global `random` module right
    after `accelerate.utils.set_seed(config.seed, device_specific=True)`, and
    nothing else in that script draws from python's `random`. So the sequence of
    prompts it trains on is fully determined by the state `random` has
    immediately after set_seed.

    Construct this immediately after set_seed: it snapshots that state. Every
    `with iso:` block then swaps the snapshot in, runs (e.g. random.sample /
    config.prompt_fn), saves the advanced state back, and restores whatever the
    global state was. Result: the prompt stream is identical to the original
    script's, even if a new reward model, library or code path in THIS script
    happens to consume the global `random` somewhere else. It also works for the
    built-in prompt_fns in ddpo_pytorch/prompts.py, which call `random.choice`
    internally and cannot be given an explicit RNG.
    """

    def __init__(self):
        self._state = random.getstate()

    @contextlib.contextmanager
    def __call__(self):
        outer = random.getstate()
        random.setstate(self._state)
        try:
            yield
        finally:
            self._state = random.getstate()
            random.setstate(outer)


def rollout_seed(config, epoch, b, process_index):
    """The exact per-(epoch, minibatch, rank) seed of the original script."""
    return config.seed + epoch * 100_003 + b * 97 + process_index


def log_rollout(path, epoch, b, gen_seed, prompts):
    """One line per rollout minibatch. Diff this file between two runs to prove
    they trained on identical prompts + initial noise."""
    with open(path, "a") as f:
        f.write(json.dumps({"epoch": epoch, "minibatch": b, "gen_seed": gen_seed,
                            "prompts": prompts}) + "\n")


# ---------------------------------------------------------------------------
# COCO captions (verbatim logic of the original script, so caption ORDER - and
# hence random.sample output - is identical)
# ---------------------------------------------------------------------------

def load_coco_captions(ann_dir, split, logger):
    candidates = []
    if split in ("train", "both"):
        candidates.append(os.path.join(ann_dir, "captions_train2017.json"))
    if split in ("val", "both"):
        candidates.append(os.path.join(ann_dir, "captions_val2017.json"))
    captions = []
    for cpath in candidates:
        cpath = os.path.abspath(cpath)
        if not os.path.exists(cpath):
            logger.warning(f"COCO file not found: {cpath}")
            continue
        with open(cpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        for a in data.get("annotations", []):
            cap = a.get("caption")
            if cap and isinstance(cap, str):
                captions.append(cap)
        logger.info(f"Loaded {len(data['annotations'])} captions from {cpath}")
    return captions or None


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def pil_to_tensor01(images, device="cpu"):
    arr = np.stack([np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0 for im in images])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).to(device)


def save_side_by_side(policy_images, reference_images, epoch, outdir,
                      policy_dir="student_only", policy_name="student"):
    """Same layout and file names as the original `save_side_by_side`
    (reference on the LEFT, trained model on the RIGHT)."""
    os.makedirs(outdir, exist_ok=True)
    pol_dir = os.path.join(outdir, policy_dir)
    combined_dir = os.path.join(outdir, "side_by_side")
    os.makedirs(pol_dir, exist_ok=True)
    os.makedirs(combined_dir, exist_ok=True)
    for idx in range(min(len(policy_images), len(reference_images))):
        s = policy_images[idx].convert("RGB")
        t = reference_images[idx].convert("RGB")
        h = min(s.height, t.height)
        s = s.resize((h, h), Image.Resampling.LANCZOS)
        t = t.resize((h, h), Image.Resampling.LANCZOS)
        s.save(os.path.join(pol_dir, f"epoch{epoch}_{policy_name}{idx}.png"))
        combined = Image.new("RGB", (t.width + s.width, h))
        combined.paste(t, (0, 0))
        combined.paste(s, (t.width, 0))
        combined.save(os.path.join(combined_dir, f"epoch{epoch}_sample{idx}.png"))


# ---------------------------------------------------------------------------
# Saving a LoRA-trained pipeline so that plain from_pretrained() loads it
# ---------------------------------------------------------------------------

def _default_attn_processor():
    from diffusers.models.attention_processor import AttnProcessor, AttnProcessor2_0
    import torch.nn.functional as F
    return AttnProcessor2_0() if hasattr(F, "scaled_dot_product_attention") else AttnProcessor()


@torch.no_grad()
def save_merged_pipeline(pipeline, out_dir):
    """save_pretrained() with the LoRA adapters MERGED into the base weights.

    Why: with diffusers 0.17.1, `pipeline.save_pretrained()` on a UNet carrying
    LoRAAttnProcessors writes the LoRA tensors under `...processor.to_q_lora...`
    keys, and `StableDiffusionPipeline.from_pretrained(dir)` then DROPS them with
    only a "Some weights ... were not used" warning - the loaded model is the base
    model. Merging W <- W + up @ down (x alpha/rank if set; LoRA scale is 1 in
    training) gives a plain SD checkpoint that loads correctly anywhere, e.g.
    scripts/stabel diffusion/evaluate.py, with no code change.

    The live pipeline is left bit-identical: original weights are copied back and
    the same LoRA processor objects are re-attached (the optimizer / DDP wrapper
    hold references to exactly those modules).
    """
    from diffusers.models.attention_processor import LoRAAttnProcessor
    unet = pipeline.unet
    lora_procs = dict(unet.attn_processors)
    if not any(hasattr(p, "to_q_lora") for p in lora_procs.values()):
        pipeline.save_pretrained(out_dir)          # nothing to merge (full fine-tuning)
        return

    backups = []
    for name, proc in lora_procs.items():
        if not hasattr(proc, "to_q_lora"):
            continue
        attn = unet.get_submodule(name[: -len(".processor")])
        for lin, lora in ((attn.to_q, proc.to_q_lora), (attn.to_k, proc.to_k_lora),
                          (attn.to_v, proc.to_v_lora), (attn.to_out[0], proc.to_out_lora)):
            delta = lora.up.weight.float() @ lora.down.weight.float()
            if getattr(lora, "network_alpha", None) is not None:
                delta = delta * (lora.network_alpha / lora.rank)
            backups.append((lin, lin.weight.detach().clone()))
            lin.weight.copy_((lin.weight.float() + delta.to(lin.weight.device)).to(lin.weight.dtype))

    unet.set_attn_processor({k: _default_attn_processor() for k in lora_procs})
    try:
        pipeline.save_pretrained(out_dir)
    finally:
        for lin, w in backups:
            lin.weight.copy_(w)
        unet.set_attn_processor(lora_procs)


# ---------------------------------------------------------------------------
# Fixed-seed evaluation tracker
# ---------------------------------------------------------------------------

class EvalTracker:
    """Scores the fixed-seed eval images with the SAME composite reward used for
    training and keeps thumbnails so the injection can be shown as one strip per
    prompt across epochs.

    Files written to `outdir`:
      eval_metrics.jsonl        one line per evaluated epoch (means over eval prompts)
      eval_metrics_per_image.jsonl  the same, per prompt
      progression/prompt{i}.png  reference | init | ... | last, labelled
      progression/all_prompts.png  all prompts stacked
      eval_curves.png/.pdf       every logged metric vs epoch, reference as dashed line
    """

    def __init__(self, outdir, prompts, reward_fn, max_columns=10, thumb=256):
        self.outdir = outdir
        self.prompts = list(prompts)
        self.reward_fn = reward_fn
        self.max_columns = max_columns
        self.thumb = thumb
        self.history = []                  # [(label, epoch_num, metrics_mean)]
        self.thumbs = []                   # [(label, [PIL thumbs])]
        self.reference_metrics = None
        self.reference_thumbs = None

    def _score(self, policy_images, reference_images):
        pol = pil_to_tensor01(policy_images)
        ref = pil_to_tensor01(reference_images) if reference_images is not None else None
        with torch.no_grad():
            total, details = self.reward_fn(pol, ref, self.prompts)
        details = dict(details)
        details["total"] = list(total)
        return details

    def set_reference(self, reference_images, score=True):
        """Score the (frozen) reference images once - teacher for distillation,
        the un-fine-tuned model for RL fine-tuning - and keep them as column 0."""
        self.reference_thumbs = [im.convert("RGB").resize((self.thumb, self.thumb)) for im in reference_images]
        if score:
            try:
                d = self._score(reference_images, reference_images)
                self.reference_metrics = {k: float(np.mean(v)) for k, v in d.items()}
            except Exception as e:  # a reward that is degenerate on (ref, ref) is not worth a crash
                print(f"[eval] could not score reference images ({e})")

    def record(self, label, epoch_num, policy_images, reference_images):
        d = self._score(policy_images, reference_images)
        mean = {k: float(np.mean(v)) for k, v in d.items()}
        self.history.append((label, epoch_num, mean))
        self.thumbs.append((label, [im.convert("RGB").resize((self.thumb, self.thumb)) for im in policy_images]))
        with open(os.path.join(self.outdir, "eval_metrics.jsonl"), "a") as f:
            f.write(json.dumps({"epoch": label, **mean}) + "\n")
        with open(os.path.join(self.outdir, "eval_metrics_per_image.jsonl"), "a") as f:
            for i, p in enumerate(self.prompts):
                f.write(json.dumps({"epoch": label, "prompt_idx": i, "prompt": p,
                                    **{k: float(v[i]) for k, v in d.items()}}) + "\n")
        return mean

    # -- figures -------------------------------------------------------------

    def _columns(self):
        cols = self.thumbs
        if len(cols) > self.max_columns:
            idx = np.unique(np.linspace(0, len(cols) - 1, self.max_columns).round().astype(int))
            cols = [cols[i] for i in idx]
        return cols

    def _label(self, im, text):
        im = im.copy()
        d = ImageDraw.Draw(im)
        try:
            font = ImageFont.load_default(size=15)      # Pillow >= 10.1
        except TypeError:
            font = ImageFont.load_default()
        d.rectangle([0, 0, im.width, 20], fill=(0, 0, 0))
        d.text((4, 2), text, fill=(255, 255, 255), font=font)
        return im

    def save_progression(self, metric_key="total"):
        if not self.thumbs:
            return
        outdir = os.path.join(self.outdir, "progression")
        os.makedirs(outdir, exist_ok=True)
        cols = self._columns()
        metric_by_label = {lab: m for lab, _, m in self.history}
        rows = []
        for i in range(len(self.prompts)):
            tiles = []
            if self.reference_thumbs is not None:
                txt = "reference"
                if self.reference_metrics and metric_key in self.reference_metrics:
                    txt += f"  {metric_key}={self.reference_metrics[metric_key]:.3f}"
                tiles.append(self._label(self.reference_thumbs[i], txt))
            for lab, ims in cols:
                val = metric_by_label.get(lab, {}).get(metric_key)
                txt = f"ep {lab}" + (f"  {metric_key}={val:.3f}" if val is not None else "")
                tiles.append(self._label(ims[i], txt))
            row = Image.new("RGB", (self.thumb * len(tiles), self.thumb), "white")
            for j, t in enumerate(tiles):
                row.paste(t, (j * self.thumb, 0))
            row.save(os.path.join(outdir, f"prompt{i}.png"))
            rows.append(row)
        grid = Image.new("RGB", (rows[0].width, self.thumb * len(rows)), "white")
        for i, r in enumerate(rows):
            grid.paste(r, (0, i * self.thumb))
        grid.save(os.path.join(outdir, "all_prompts.png"))

    def save_curves(self):
        if len(self.history) < 1:
            return
        import matplotlib.pyplot as plt
        keys = sorted(self.history[-1][2].keys())
        n = len(keys)
        ncol = min(4, n)
        nrow = int(np.ceil(n / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.5 * nrow), squeeze=False)
        xs = [e for _, e, _ in self.history]
        for ax, k in zip(axes.flat, keys):
            ax.plot(xs, [m.get(k, np.nan) for _, _, m in self.history], marker="o", ms=3)
            if self.reference_metrics and k in self.reference_metrics:
                ax.axhline(self.reference_metrics[k], color="#B94F4F", ls="--", lw=1, label="reference")
                ax.legend(frameon=False, fontsize=7)
            ax.set_title(k, fontsize=9)
            ax.set_xlabel("epoch (-1 = init)", fontsize=8)
            ax.grid(True, lw=0.4, alpha=0.4)
        for ax in list(axes.flat)[n:]:
            ax.axis("off")
        fig.suptitle("Fixed-seed eval images", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(self.outdir, "eval_curves.png"))
        fig.savefig(os.path.join(self.outdir, "eval_curves.pdf"))
        plt.close(fig)


def plot_train_components(stats_dir, per_epoch_details):
    """per_epoch_details: list of {key: mean} over TRAINING rollouts, one per epoch.
    Plots every reward term and raw metric (jpeg_kb, warm_frac, ...) vs epoch."""
    if not per_epoch_details:
        return
    import matplotlib.pyplot as plt
    keys = sorted({k for d in per_epoch_details for k in d})
    n = len(keys)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.5 * nrow), squeeze=False)
    for ax, k in zip(axes.flat, keys):
        ax.plot(range(len(per_epoch_details)), [d.get(k, np.nan) for d in per_epoch_details])
        ax.set_title(k, fontsize=9)
        ax.set_xlabel("epoch", fontsize=8)
        ax.grid(True, lw=0.4, alpha=0.4)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Training rollouts (prompts change every epoch)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(stats_dir, "reward_components.png"))
    fig.savefig(os.path.join(stats_dir, "reward_components.pdf"))
    plt.close(fig)
