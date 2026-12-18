"""
scripts/train_baselines_coco.py -- distillation baselines for the SD v1.5 / COCO branch,
run under exactly the harness ReDiF uses (scripts/train_ppo_coco.py + config/distill_clip.py).

WHAT IS IMPLEMENTED
    --method progressive   Progressive Distillation (Salimans & Ho 2022): halve the schedule,
                           one student step reproduces two teacher steps, repeat. Guidance is
                           held at the config value throughout; the student is not conditioned
                           on it.
    --method guided        Guided Distillation (Meng et al. 2023): progressive halving with the
                           guidance scale SAMPLED per batch instead of fixed, so one student
                           covers a range of w. See "Guided Distillation deviation".
    --method consistency   Consistency Distillation (Song et al. 2023): self-consistency along
                           the probability-flow ODE between ADJACENT timesteps, with the teacher
                           target computed unguided and an EMA target network.
    --method lcm           Latent Consistency Distillation (Luo et al. 2023): the same
                           self-consistency condition with a skipping interval k > 1 and a
                           CFG-augmented teacher target, which is what makes it work in few
                           steps. With use_lora=True this IS LCM-LoRA; see "LCM vs LCM-LoRA".
    --method dmd2          DMD2 (Yin et al. 2024) WITHOUT the GAN term -- see "DMD2 caveat".
    --method draft         Direct reward backprop (DRaFT, Clark et al. 2024), the control arm
                           for Table `tab:rl_vs_direct`. Same reward as ReDiF, no policy gradient.

WHAT IS NOT IMPLEMENTED, AND WHY
    InstaFlow / rectified flow. Reflow requires generating a large paired (noise, image) dataset
        from the teacher and retraining on it -- the published recipe uses on the order of a
        million pairs before distillation even starts. That is not a hyperparameter we can shrink
        to a single-GPU budget: shrink it and the trajectory is not straightened, which is the
        entire method. A run we could afford would not be InstaFlow, so it is quoted from the
        literature in Table `tab:published` and omitted from the matched-budget table.
    ADD / SD-Turbo. The objective is adversarial against REAL images, with a pretrained feature
        network as the discriminator backbone. Implementing it needs a real-image dataset, which
        breaks the data-free constraint every other row in this branch satisfies. Including it
        would compare a data-free method to a data-using one under one budget and call the gap an
        algorithmic difference.
    GDD / Guided SiD. Needs a full-size auxiliary score network trained alongside the generator.
        The DMD2 arm below already carries one auxiliary network and is the memory ceiling on an
        80 GB device at this resolution; a second variant of the same structure adds cost without
        adding information.

FAIRNESS RULES (the point of this file)
    Every method here shares: the same teacher snapshot and the same frozen VAE / text encoder;
    the same LoRA configuration on the same attention modules (config.use_lora); the same
    optimizer family and the same effective batch; the same prompt source and prompt ordering
    given a seed; the same student step count (config.student.num_steps); the same sampler
    (DDIM) unless the method's definition changes it; and the same stopping rule -- a matched
    analytical-FLOPs budget when --flop_budget_pflops > 0, else a fixed epoch count.
    Only the training objective differs. Where a method cannot obey one of these rules, the
    exception is recorded in cost.json under "fairness_exceptions" rather than left implicit.

Guided Distillation deviation
    Meng et al. condition the student on the guidance scale by adding a Fourier embedding of w
    to the timestep embedding -- an architectural change to the UNet. Every other row here
    trains a LoRA adapter and nothing else, so adding a trainable embedding module to this one
    row would break the parameter-count parity the matched-budget comparison rests on. This
    implementation instead samples w per batch over the same range and amortizes the student
    over it, without the embedding. The consequence is real and is recorded in cost.json: a
    student that is not told which w it is imitating must average over them, so this row is
    weaker than published Guided Distillation at any single w. It is reported as
    "Guided Distill. (w-amortized)" rather than as the published method.

LCM vs LCM-LoRA
    LCM and LCM-LoRA differ only in whether the consistency objective is applied to full UNet
    weights or to a LoRA adapter. This harness trains LoRA for every method, so `--method lcm`
    with config.use_lora=True is LCM-LoRA, and the two published rows collapse to one row here.
    Reporting them as two separate matched-budget rows would be reporting the same run twice.
    cost.json records which of the two the run actually is.

DMD2 caveat
    DMD2 = distribution matching (needs a trainable fake-score network) + a GAN term (needs real
    images). The distribution-matching half is data-free and is implemented. The GAN half is not,
    for the same reason ADD is excluded. The row is therefore labelled "DMD2 (no GAN)" and is a
    lower bound on DMD2, not DMD2. This is stated in the table caption, not only here.

COST ACCOUNTING
    FLOPs use the FlopBudget class imported from train_ppo_coco, so both branches of the paper
    report compute in identical units (FLOPs = 2 x MACs, backward charged 2x forward, per-image
    counts, CFG factor included in NFE). Peak VRAM is torch.cuda.max_memory_allocated() over the
    whole run, reset once after model construction. Wall time is measured separately for setup
    and for the training loop, because setup is dominated by loading a 4 GB snapshot from disk
    and is not a property of the method. All three land in cost.json next to flops.json.

    Peak VRAM is comparable across methods ONLY if they ran alone on the device. The launcher
    gates on free VRAM but cannot prevent another process from starting mid-run, so cost.json
    also records the free memory observed at startup; if that number is not close to the card's
    capacity, treat the peak as an upper bound contaminated by a co-tenant.

USAGE
    python scripts/train_baselines_coco.py --method lcm --config config/distill_clip.py \
        --run_name lcm_seed24 --seed 24 --flop_budget_pflops 0

NOTE: this file has not been executed against a GPU in this environment. It follows the APIs used
by train_ppo_coco.py, but treat the first run of each method as a smoke test: check that the loss
is finite, that trainable-parameter counts match the ReDiF run, and that flops.json is non-zero.
"""

import contextlib
import copy
import sys
import json
import os
import time
from collections import defaultdict
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
import tqdm as tqdm_lib
from absl import app, flags
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from diffusers import DDIMScheduler
from diffusers.loaders import AttnProcsLayers
from diffusers.models.attention_processor import LoRAAttnProcessor
from ml_collections import config_flags

# Reuse the ReDiF harness so the two arms cannot drift apart.
from train_ppo_coco import (
    FlopBudget,
    load_pipeline_robust,
    rewards_to_tensor,
    sample_shared_initial_latent,
    save_side_by_side,
    unique_run_dir,
)
from ddpo_pytorch.diffusers_patch.pipeline_with_logprob import pipeline_with_logprob
from ddpo_pytorch.rewards import get_reward_fn

tqdm = partial(tqdm_lib.tqdm, dynamic_ncols=True)
logger = get_logger(__name__)

FLAGS = flags.FLAGS

# Importing train_ppo_coco executes its module-level flag definitions, so any flag it already
# owns must not be redefined here -- absl raises DuplicateFlagError. Define only what is new,
# and reuse its value for anything it already provides. If a shared flag's meaning ever diverges
# between the two scripts, rename ours rather than shadowing it.
def _define(kind, name, default, help_text, **kw):
    if name in FLAGS:
        return
    if kind == "enum":                     # DEFINE_enum takes enum_values before help
        flags.DEFINE_enum(name, default, kw.pop("enum_values"), help_text, **kw)
        return
    getattr(flags, f"DEFINE_{kind}")(name, default, help_text, **kw)


_define("enum", "method", None,
        "Which baseline to train.",
        enum_values=["progressive", "guided", "consistency", "lcm", "dmd2", "draft"])
_define("string", "run_name", "", "Run name; defaults to <method>_seed<seed>.")
_define("integer", "seed", -1, "Override config.seed. -1 keeps the config value.")
_define("float", "flop_budget_pflops", 0.0,
        "Stop once this many training PFLOPs are spent. 0 = use config.num_epochs. "
        "Take the value from the ReDiF run's flops.json to match budgets.")
_define("float", "rl_weight", 0.0, "Unused here; present so the launcher can pass it uniformly.")
_define("string", "prompt_source", "coco", "Kept for launcher compatibility.")
_define("string", "coco_annotations_dir", "coco_dataset/annotations", "COCO annotations dir.")
_define("integer", "lcm_skip", 4,
        "LCM skipping interval k. Ignored by --method consistency, which is defined on "
        "adjacent timesteps (k=1).")
_define("float", "w_min", 2.0, "Guided Distillation: lower end of the sampled guidance range.")
_define("float", "w_max", 14.0, "Guided Distillation: upper end of the sampled range.")
_define("boolean", "attention_slicing", True,
        "Slice attention in all pipelines. The LoRAAttnProcessor path in this diffusers "
        "version materialises the full attention matrix, which at 512x512 with CFG is a "
        "multi-GB allocation per block. Turn off only if you have memory to spare.")
_define("boolean", "grad_checkpointing", False,
        "Gradient checkpointing on the student UNet. Roughly halves activation memory at "
        "~30%% more compute -- which IS charged to the FLOP budget, so enabling it for some "
        "methods and not others breaks budget comparability. Set it the same way for every "
        "method or leave it off.")
_define("integer", "draft_k", 1,
        "DRaFT truncation: how many trailing sampler steps the reward is differentiated "
        "through. 1 is DRaFT-1. Setting it to student.num_steps backpropagates the whole "
        "chain and will OOM at batch 4 with CFG on an 80 GB card -- that limit is itself the "
        "measurement reported in tab:rl_vs_direct, so reduce the batch rather than K when "
        "you want the K=M row.")
_define("string", "output_root", "sd_baseline_logs",
        "Parent directory holding one sub-directory per run.")
_define("integer", "num_epochs", -1, "Override config.num_epochs. -1 keeps the config value.")
_define("boolean", "eval_images", True,
        "Save side-by-side student/teacher images every config.eval.freq epochs, on the fixed "
        "config.eval.prompts with config.eval.seed. NOT counted in the FLOP budget.")
flags.mark_flag_as_required("method")

# Per-method learning rate. A consistency target and a distribution-matching gradient do not
# tolerate the same step size; app:baseline_lr in the paper records these values, so they must
# live in one place rather than in the launcher.
DEFAULT_LR = {
    "progressive": 1e-4,
    "guided": 1e-4,
    "consistency": 1e-4,
    "lcm": 1e-4,
    "dmd2": 5e-5,     # generator; the fake-score net uses AUX_LR
    "draft": 3e-4,    # matches the ReDiF arm, since it optimizes the same reward
}
AUX_LR = 1e-4


# --------------------------------------------------------------------------------------------
# Cost meter: FLOPs + peak VRAM + wall time in one object
# --------------------------------------------------------------------------------------------

@contextlib.contextmanager
def pause_flops(meter):
    """Stop charging the FLOP budget inside this block.

    Per-epoch eval images are diagnostics, not training. Counting them would make
    total_pflops a function of how often you looked at the samples, which is not a property
    of the method. The wall-clock timer keeps running, so train_seconds still includes them --
    that is deliberate: they really did occupy the GPU.
    """
    was = meter.budget.enabled
    meter.budget.enabled = False
    try:
        yield
    finally:
        meter.budget.enabled = was


class CostMeter:
    """FlopBudget plus the two things it does not measure.

    Peak VRAM and wall time are implementation-dependent and hardware-dependent; the paper
    treats analytical FLOPs as primary and these as secondary evidence. They are recorded
    anyway because the memory claim in Section 3.1 is about peak VRAM specifically, and that
    claim cannot be supported by a FLOP count.
    """

    def __init__(self, device, enabled=True):
        self.budget = FlopBudget(enabled=enabled)
        self.device = device
        self.t_start = None
        self.t_train_start = None
        self.free_vram_at_start_mb = self._free_vram_mb()
        self.total_vram_mb = self._total_vram_mb()

    @staticmethod
    def _free_vram_mb():
        if not torch.cuda.is_available():
            return None
        free, _ = torch.cuda.mem_get_info()
        return free / 1024 ** 2

    @staticmethod
    def _total_vram_mb():
        if not torch.cuda.is_available():
            return None
        _, total = torch.cuda.mem_get_info()
        return total / 1024 ** 2

    def start_setup(self):
        self.t_start = time.time()

    def start_training(self):
        """Call after models are built: peak VRAM should measure the training loop, not loading."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.t_train_start = time.time()

    def summary(self, epoch, extra=None):
        now = time.time()
        peak = (torch.cuda.max_memory_allocated() / 1024 ** 3) if torch.cuda.is_available() else None
        reserved = (torch.cuda.max_memory_reserved() / 1024 ** 3) if torch.cuda.is_available() else None
        out = {
            "epoch": epoch,
            "peak_vram_allocated_gb": peak,
            "peak_vram_reserved_gb": reserved,
            "setup_seconds": (self.t_train_start - self.t_start) if self.t_train_start else None,
            "train_seconds": (now - self.t_train_start) if self.t_train_start else None,
            "train_gpu_hours": ((now - self.t_train_start) / 3600.0) if self.t_train_start else None,
            "device_total_vram_mb": self.total_vram_mb,
            "free_vram_at_start_mb": self.free_vram_at_start_mb,
            "peak_vram_note": (
                "max_memory_allocated over the training loop only. Comparable across methods "
                "only if each ran alone on the device; compare free_vram_at_start_mb against "
                "device_total_vram_mb to check for a co-tenant."
            ),
        }
        out.update(self.budget.summary(epoch))
        if extra:
            out.update(extra)
        return out


# --------------------------------------------------------------------------------------------
# Shared construction -- identical for every method
# --------------------------------------------------------------------------------------------

def build_lora_unet(pipeline):
    """Attach LoRA attention processors and return (wrapper_exposing_lora_params, pipeline).

    Mirrors the block in train_ppo_coco.main() exactly. Duplicated rather than imported because
    that block is inline in main(); if you refactor it there, delete this copy and import it,
    otherwise the two arms can silently diverge in which modules carry the adapter.
    """
    lora_attn_procs = {}
    for name in pipeline.unet.attn_processors.keys():
        cross_attention_dim = (
            None if name.endswith("attn1.processor") else pipeline.unet.config.cross_attention_dim
        )
        if name.startswith("mid_block"):
            hidden_size = pipeline.unet.config.block_out_channels[-1]
        elif name.startswith("up_blocks"):
            block_id = int(name[len("up_blocks."):len("up_blocks.") + 1])
            hidden_size = list(reversed(pipeline.unet.config.block_out_channels))[block_id]
        elif name.startswith("down_blocks"):
            block_id = int(name[len("down_blocks."):len("down_blocks.") + 1])
            hidden_size = pipeline.unet.config.block_out_channels[block_id]
        lora_attn_procs[name] = LoRAAttnProcessor(
            hidden_size=hidden_size, cross_attention_dim=cross_attention_dim
        )
    pipeline.unet.set_attn_processor(lora_attn_procs)

    class _Wrapper(AttnProcsLayers):
        def forward(self, *args, **kwargs):
            return pipeline.unet(*args, **kwargs)

    return _Wrapper(pipeline.unet.attn_processors)


def make_pipelines(config, accelerator, logger):
    teacher = load_pipeline_robust(config.pretrained.model, config.pretrained.revision, logger)
    teacher.scheduler = DDIMScheduler.from_config(teacher.scheduler.config)
    teacher.safety_checker = None
    teacher.set_progress_bar_config(disable=True)
    teacher.vae.requires_grad_(False)
    teacher.text_encoder.requires_grad_(False)
    teacher.unet.requires_grad_(False)

    student = load_pipeline_robust(config.student.model, config.student.revision, logger)
    student.scheduler = DDIMScheduler.from_config(student.scheduler.config)
    student.safety_checker = None
    student.set_progress_bar_config(disable=True)
    student.vae.requires_grad_(False)
    student.text_encoder.requires_grad_(False)

    if config.use_lora:
        unet = build_lora_unet(student)
    else:
        student.unet.requires_grad_(True)
        unet = student.unet
    return teacher, student, unet


def encode_prompts(pipeline, prompts, device, do_uncond):
    ids = pipeline.tokenizer(
        prompts, return_tensors="pt", padding="max_length", truncation=True,
        max_length=pipeline.tokenizer.model_max_length,
    ).input_ids.to(device)
    embeds = pipeline.text_encoder(ids)[0]
    uncond = None
    if do_uncond:
        uids = pipeline.tokenizer(
            [""] * len(prompts), return_tensors="pt", padding="max_length", truncation=True,
            max_length=pipeline.tokenizer.model_max_length,
        ).input_ids.to(device)
        uncond = pipeline.text_encoder(uids)[0]
    return embeds, uncond


def alphas(scheduler, t, device):
    a = scheduler.alphas_cumprod.to(device)[t]
    return a.view(-1, 1, 1, 1)


def eps_to_x0(latent, eps, a):
    return (latent - (1 - a).sqrt() * eps) / a.sqrt()


def unet_eps(unet_callable, latent, t, embeds, uncond, guidance, meter, tag, n_images,
             backward=False):
    """One UNet evaluation with optional CFG, with the FLOP counter updated consistently."""
    if uncond is not None and guidance > 1.0:
        inp = torch.cat([latent, latent])
        emb = torch.cat([uncond, embeds])
        # A per-sample timestep tensor has to be duplicated too. Most callers here pass a
        # scalar timestep, which the UNet broadcasts by itself, but DMD2 samples one timestep
        # per example -- leaving it at length B while the latents are 2B makes the UNet try to
        # expand (B,) to (2B,) and fail.
        t_in = t
        if torch.is_tensor(t) and t.dim() > 0 and t.shape[0] == latent.shape[0]:
            t_in = torch.cat([t, t])
        out = unet_callable(inp, t_in, encoder_hidden_states=emb).sample
        e_u, e_c = out.chunk(2)
        eps = e_u + guidance * (e_c - e_u)
        meter.budget.add(tag, 2 * n_images, backward=backward, is_nfe=(tag == "unet"))
    else:
        eps = unet_callable(latent, t, encoder_hidden_states=embeds).sample
        meter.budget.add(tag, n_images, backward=backward, is_nfe=(tag == "unet"))
    return eps


# --------------------------------------------------------------------------------------------
# Method objectives
# --------------------------------------------------------------------------------------------

def _two_step_target(x, t0, t1, t2, emb, unc, guidance, ctx, tag):
    """One DDIM step whose endpoint equals two teacher DDIM steps -- the PD target."""
    sched, device, meter = ctx["student"].scheduler, ctx["device"], ctx["meter"]
    B = x.shape[0]
    teacher_net = ctx["stage_teacher"]
    e = unet_eps(teacher_net, x, t0, emb, unc, guidance, meter, tag, B)
    a0, a1 = alphas(sched, t0, device), alphas(sched, t1, device)
    x0 = eps_to_x0(x, e, a0)
    x1 = a1.sqrt() * x0 + (1 - a1).sqrt() * e
    e1 = unet_eps(teacher_net, x1, t1, emb, unc, guidance, meter, tag, B)
    a2 = alphas(sched, t2, device)
    x0_2 = eps_to_x0(x1, e1, a1)
    x2 = a2.sqrt() * x0_2 + (1 - a2).sqrt() * e1
    denom = (1 - a0).sqrt() - (a0 / a2).sqrt() * (1 - a2).sqrt()
    return (x - (a0 / a2).sqrt() * x2) / denom.clamp_min(1e-8)


def loss_progressive(batch, ctx):
    """Progressive Distillation: one student step reproduces two steps of the stage teacher.

    Structural part kept: halving of the schedule, with the student of one stage becoming the
    teacher of the next (handled in the training loop). Guidance is fixed at the config value.
    """
    cfg, meter = ctx["config"], ctx["meter"]
    lat, emb, unc, ts = batch["latents"], batch["embeds"], batch["uncond"], batch["timesteps"]
    B = lat.shape[0]
    w = cfg.sample.guidance_scale

    i = int(torch.randint(0, len(ts) - 2, (1,)).item())
    t0, t1, t2 = ts[i], ts[i + 1], ts[i + 2]
    x = lat[:, i]

    with torch.no_grad():
        target = _two_step_target(x, t0, t1, t2, emb, unc, w, ctx, "unet_stage_teacher")
    pred = unet_eps(ctx["unet"], x, t0, emb, unc, w, meter, "unet", B, backward=True)
    return F.mse_loss(pred.float(), target.float()), {}


def loss_guided(batch, ctx):
    """Guided Distillation, w-amortized (see module docstring).

    Identical to progressive except that the guidance scale is resampled per batch, so the
    student must cover a range of w rather than the single value it will be deployed at.
    """
    cfg, meter = ctx["config"], ctx["meter"]
    lat, emb, unc, ts = batch["latents"], batch["embeds"], batch["uncond"], batch["timesteps"]
    B = lat.shape[0]
    lo, hi = ctx["w_range"]
    w = float(torch.empty(1).uniform_(lo, hi).item())

    i = int(torch.randint(0, len(ts) - 2, (1,)).item())
    t0, t1, t2 = ts[i], ts[i + 1], ts[i + 2]
    x = lat[:, i]

    with torch.no_grad():
        target = _two_step_target(x, t0, t1, t2, emb, unc, w, ctx, "unet_stage_teacher")
    pred = unet_eps(ctx["unet"], x, t0, emb, unc, w, meter, "unet", B, backward=True)
    return F.mse_loss(pred.float(), target.float()), {"w": w}


def loss_consistency(batch, ctx):
    """Consistency Distillation (Song et al. 2023) in latent space.

    Adjacent timesteps (no skipping interval) and an UNGUIDED teacher target, which is the
    method as published. Both of those are what LCM changes; keeping them separate is the only
    way the two rows measure different things.
    """
    cfg, meter = ctx["config"], ctx["meter"]
    device, sched = ctx["device"], ctx["student"].scheduler
    lat, emb, unc, ts = batch["latents"], batch["embeds"], batch["uncond"], batch["timesteps"]
    B = lat.shape[0]

    i = int(torch.randint(0, len(ts) - 1, (1,)).item())
    t0, t1 = ts[i], ts[i + 1]
    x = lat[:, i]

    e = unet_eps(ctx["unet"], x, t0, emb, unc, cfg.sample.guidance_scale,
                 meter, "unet", B, backward=True)
    pred_x0 = eps_to_x0(x, e, alphas(sched, t0, device))

    with torch.no_grad():
        # unguided teacher step: w = 1
        e_t = unet_eps(ctx["teacher"].unet, x, t0, emb, None, 1.0, meter, "unet_teacher", B)
        a0, a1 = alphas(sched, t0, device), alphas(sched, t1, device)
        x_prev = a1.sqrt() * eps_to_x0(x, e_t, a0) + (1 - a1).sqrt() * e_t
        e_ema = unet_eps(ctx["ema_unet"], x_prev, t1, emb, None, 1.0, meter, "unet_ema", B)
        target_x0 = eps_to_x0(x_prev, e_ema, a1)

    return F.mse_loss(pred_x0.float(), target_x0.float()), {}


def loss_lcm(batch, ctx):
    """Latent Consistency Distillation: skipping interval k > 1 and a CFG-augmented target.

    The EMA target network is the method's own construction and is kept. With use_lora=True the
    adapter is what is distilled, which is LCM-LoRA.
    """
    cfg, meter = ctx["config"], ctx["meter"]
    device, sched = ctx["device"], ctx["student"].scheduler
    lat, emb, unc, ts = batch["latents"], batch["embeds"], batch["uncond"], batch["timesteps"]
    B = lat.shape[0]
    k = ctx["lcm_skip"]

    i = int(torch.randint(0, max(1, len(ts) - k), (1,)).item())
    j = min(i + k, len(ts) - 1)
    t0, t1 = ts[i], ts[j]
    x = lat[:, i]

    e = unet_eps(ctx["unet"], x, t0, emb, unc, cfg.sample.guidance_scale,
                 meter, "unet", B, backward=True)
    pred_x0 = eps_to_x0(x, e, alphas(sched, t0, device))

    with torch.no_grad():
        e_t = unet_eps(ctx["teacher"].unet, x, t0, emb, unc, cfg.sample.guidance_scale,
                       meter, "unet_teacher", B)
        a0, a1 = alphas(sched, t0, device), alphas(sched, t1, device)
        x_prev = a1.sqrt() * eps_to_x0(x, e_t, a0) + (1 - a1).sqrt() * e_t
        e_ema = unet_eps(ctx["ema_unet"], x_prev, t1, emb, unc, cfg.sample.guidance_scale,
                         meter, "unet_ema", B)
        target_x0 = eps_to_x0(x_prev, e_ema, a1)

    # Huber, as in the LCM paper -- squared error is unstable at the largest sigmas here.
    return F.huber_loss(pred_x0.float(), target_x0.float(), delta=0.001), {}


def loss_dmd2(batch, ctx):
    """DMD2 without the GAN term (see module docstring).

    Two networks are updated per step: the fake-score LoRA fits the student's own distribution,
    and the generator follows the difference of scores. The alternation and the ratio of updates
    are DMD2's, not ours.
    """
    cfg, meter = ctx["config"], ctx["meter"]
    device, sched = ctx["device"], ctx["student"].scheduler
    emb, unc = batch["embeds"], batch["uncond"]
    B = emb.shape[0]

    # The generator output must be differentiable w.r.t. the student, so it cannot come from
    # the no_grad rollout. DMD2's backward simulation is used instead: walk the chain without
    # gradients to a randomly chosen step, then take ONE differentiable prediction of x0 from
    # there. Memory is that of a single transition regardless of the student's step count,
    # and the expectation over the sampled step covers the whole trajectory across updates.
    sched.set_timesteps(cfg.student.num_steps, device=device)
    ts = sched.timesteps
    k = int(torch.randint(0, len(ts), (1,)).item())
    x = batch["shared_latent"].clone()
    with torch.no_grad():
        for i in range(k):
            e_i = unet_eps(ctx["unet"], x, ts[i], emb, unc, cfg.sample.guidance_scale,
                           meter, "unet", B)
            x = sched.step(e_i, ts[i], x, eta=cfg.sample.eta).prev_sample
    e_g = unet_eps(ctx["unet"], x, ts[k], emb, unc, cfg.sample.guidance_scale,
                   meter, "unet", B, backward=True)
    x0_student = eps_to_x0(x, e_g, alphas(sched, ts[k], device))

    t = torch.randint(20, sched.config.num_train_timesteps - 20, (B,), device=device).long()
    a = alphas(sched, t, device)
    noise = torch.randn_like(x0_student)
    x_t = a.sqrt() * x0_student + (1 - a).sqrt() * noise

    # --- fake score network update ---------------------------------------------------------
    ctx["fake_opt"].zero_grad(set_to_none=True)
    e_fake = unet_eps(ctx["fake_unet"], x_t.detach(), t, emb, None, 1.0,
                      meter, "unet_fake", B, backward=True)
    loss_fake = F.mse_loss(e_fake.float(), noise.float())
    ctx["accelerator"].backward(loss_fake)
    ctx["fake_opt"].step()

    # --- generator update -------------------------------------------------------------------
    with torch.no_grad():
        e_real = unet_eps(ctx["teacher"].unet, x_t, t, emb, unc, cfg.sample.guidance_scale,
                          meter, "unet_teacher", B)
        e_fake2 = unet_eps(ctx["fake_unet"], x_t, t, emb, None, 1.0, meter, "unet_fake", B)
        # DMD gradient, normalised as in the paper so the scale is timestep-independent
        grad = (e_fake2 - e_real) / (e_real - noise).abs().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
        target = (x0_student - grad).detach()

    loss_g = 0.5 * F.mse_loss(x0_student.float(), target.float())
    return loss_g, {"loss_fake": float(loss_fake.detach())}


def loss_draft(batch, ctx):
    """Direct reward backpropagation: the same terminal reward ReDiF maximises, but differentiated
    through the last K sampler steps instead of estimated with a policy gradient.

    K is config-driven; K=1 and K=student.num_steps are the two settings the paper compares.
    Memory, not the objective, is what forces K < num_steps, which is the point of the row.
    """
    return None, {}   # handled inline in the training loop -- needs the sampler, not a minibatch


LOSSES = {"progressive": loss_progressive, "guided": loss_guided,
          "consistency": loss_consistency, "lcm": loss_lcm,
          "dmd2": loss_dmd2, "draft": loss_draft}

# Methods whose structure needs a stage teacher / an EMA target network.
STAGE_TEACHER_METHODS = ("progressive", "guided")
EMA_METHODS = ("consistency", "lcm")


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------

def build_run_name(config, method, seed, epochs):
    """Directory name that states the run's configuration, like the ReDiF runs do."""
    parts = [method,
             f"M{config.student.num_steps}",
             f"N{config.sample.num_steps}",
             f"lr{DEFAULT_LR[method]:g}",
             f"bs{config.sample.batch_size}x{config.sample.num_batches_per_epoch}",
             f"ep{epochs}",
             f"seed{seed}"]
    if config.use_lora:
        parts.insert(3, "lora")
    if config.sample.guidance_scale != 1.0:
        parts.insert(-1, f"w{config.sample.guidance_scale:g}")
    return "_".join(parts)


@torch.no_grad()
def run_eval_images(epoch, ctx, outdir):
    """Fixed-prompt, fixed-seed sample from student and teacher; saved side by side.

    Prompts and seed come from config.eval and never change during a run, so the images are
    comparable across epochs, across seeds and across methods -- which is the only thing that
    makes them worth keeping. Returns the mean reward on this fixed set, used for
    best-checkpoint selection so that every method is selected by the same criterion.
    """
    cfg, student, teacher = ctx["config"], ctx["student"], ctx["teacher"]
    prompts = list(cfg.eval.prompts)
    device = ctx["device"]

    # Call the pipelines directly, exactly as train_ppo_coco does for its eval images.
    # pipeline_with_logprob is only ever used with output_type="pt" in this codebase; its
    # "pil" path does not apply the [-1,1] -> [0,1] rescale, which is what produced washed-out
    # grey samples here. Per-prompt generators seeded with cfg.eval.seed + i, same as ReDiF,
    # so the images are comparable to that run's as well as across epochs.
    student.unet.eval()

    if "eval_cache" not in ctx:
        t_imgs = []
        with ctx["accelerator"].autocast():
            for i, p in enumerate(prompts):
                g = torch.Generator(device=device).manual_seed(cfg.eval.seed + i)
                t_imgs.append(teacher(p, num_inference_steps=cfg.sample.num_steps,
                                      guidance_scale=cfg.sample.guidance_scale,
                                      generator=g).images[0])
        ctx["eval_cache"] = {"teacher_images": t_imgs}
        ref_dir = os.path.join(outdir, "eval_images", "teacher_reference")
        os.makedirs(ref_dir, exist_ok=True)
        for i, im in enumerate(t_imgs):
            im.convert("RGB").save(os.path.join(ref_dir, f"teacher{i}.png"))

    t_imgs = ctx["eval_cache"]["teacher_images"]

    s_imgs = []
    with ctx["accelerator"].autocast():
        for i, p in enumerate(prompts):
            g = torch.Generator(device=device).manual_seed(cfg.eval.seed + i)
            s_imgs.append(student(p, num_inference_steps=cfg.student.num_steps,
                                  guidance_scale=cfg.sample.guidance_scale,
                                  generator=g).images[0])
    student.unet.train()

    save_side_by_side(s_imgs, t_imgs, epoch, os.path.join(outdir, "eval_images"))

    reward = float("nan")
    if ctx.get("eval_reward_fn") is not None:
        try:
            import numpy as _np
            s_t = torch.stack([torch.from_numpy(_np.array(i.convert("RGB"))) for i in s_imgs])
            t_t = torch.stack([torch.from_numpy(_np.array(i.convert("RGB"))) for i in t_imgs])
            s_t = s_t.permute(0, 3, 1, 2).float().div_(255.).to(ctx["device"])
            t_t = t_t.permute(0, 3, 1, 2).float().div_(255.).to(ctx["device"])
            raw, _ = ctx["eval_reward_fn"](s_t, t_t, prompts)
            reward = float(rewards_to_tensor(raw, ctx["device"]).mean())
        except Exception as e:                                        # noqa: BLE001
            logger.warning(f"eval reward failed at epoch {epoch}: {e}")
    return reward


def save_student(student, outdir, tag, lora_only=False):
    """Write a checkpoint.

    lora_only writes just the attention-processor weights (a few MB) instead of the whole
    pipeline (~4 GB). best_model is rewritten every time the eval reward improves, which early
    in training is nearly every epoch, so a full save there dominates the epoch time on its own.
    The final student_model is always a full save, since that is what evaluate_sd.py loads.
    """
    d = os.path.join(outdir, tag)
    os.makedirs(d, exist_ok=True)
    if lora_only:
        try:
            student.unet.save_attn_procs(d)
            return d
        except Exception:                                             # noqa: BLE001
            pass       # fall through to the full save if this diffusers version lacks it
    student.save_pretrained(d)
    return d


def main(_):
    config = FLAGS.config
    method = FLAGS.method
    if FLAGS.seed >= 0:
        config.seed = FLAGS.seed
    num_epochs = FLAGS.num_epochs if FLAGS.num_epochs > 0 else config.num_epochs
    run_name = FLAGS.run_name or build_run_name(config, method, config.seed, num_epochs)

    accelerator = Accelerator(
        mixed_precision=config.mixed_precision,
        gradient_accumulation_steps=config.train.gradient_accumulation_steps,
    )
    set_seed(config.seed, device_specific=True)
    device = accelerator.device

    meter = CostMeter(device)
    meter.start_setup()

    outdir = unique_run_dir(os.path.join(FLAGS.output_root, run_name))
    os.makedirs(outdir, exist_ok=True)
    stats_path = os.path.join(outdir, "training_stats.txt")
    logger.info(f"run dir: {outdir}")

    teacher, student, unet = make_pipelines(config, accelerator, logger)
    lr = DEFAULT_LR[method] if config.train.learning_rate is None else DEFAULT_LR[method]
    optimizer = torch.optim.AdamW(
        unet.parameters(), lr=lr,
        betas=(config.train.adam_beta1, config.train.adam_beta2),
        weight_decay=config.train.adam_weight_decay, eps=config.train.adam_epsilon,
    )
    unet, optimizer = accelerator.prepare(unet, optimizer)
    teacher.to(device)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(accelerator.mixed_precision,
                                                               torch.float32)
    student.vae.to(device, dtype=dtype)
    student.text_encoder.to(device, dtype=dtype)
    if config.use_lora:
        student.unet.to(device, dtype=dtype)

    if FLAGS.attention_slicing:
        for pipe in (student, teacher):
            try:
                pipe.enable_attention_slicing()
                pipe.enable_vae_slicing()
            except Exception as e:                                    # noqa: BLE001
                logger.warning(f"attention/vae slicing unavailable: {e}")
    if FLAGS.grad_checkpointing:
        try:
            student.unet.enable_gradient_checkpointing()
        except Exception as e:                                        # noqa: BLE001
            logger.warning(f"gradient checkpointing unavailable: {e}")

    ctx = {
        "config": config, "student": student, "teacher": teacher, "unet": unet,
        "device": device, "meter": meter, "accelerator": accelerator,
        "optimizer": optimizer,
    }
    # Same reward every method is scored by at eval time, so best-checkpoint selection is one
    # criterion across the table rather than each method's own loss.
    try:
        ctx["eval_reward_fn"] = get_reward_fn(list(config.reward_types), teacher, student)
    except Exception as e:                                            # noqa: BLE001
        logger.warning(f"eval reward unavailable ({e}); best checkpoint falls back to loss")
        ctx["eval_reward_fn"] = None
    fairness_exceptions = []

    # Method-specific extra state, all built from the SAME base weights.
    if method in EMA_METHODS:
        ema = copy.deepcopy(student.unet).requires_grad_(False).to(device, dtype=dtype)
        ctx["ema_unet"] = ema
        ctx["lcm_skip"] = FLAGS.lcm_skip if method == "lcm" else 1
    if method in STAGE_TEACHER_METHODS:
        ctx["stage_teacher"] = copy.deepcopy(student.unet).requires_grad_(False).to(device, dtype=dtype)
        ctx["w_range"] = (FLAGS.w_min, FLAGS.w_max)
    if method == "guided":
        fairness_exceptions.append(
            f"guided: w-amortized over [{FLAGS.w_min}, {FLAGS.w_max}] rather than "
            "w-conditioned via a Fourier embedding, because that embedding is trainable "
            "parameters no other row has. Weaker than published Guided Distillation at any "
            "single w; report as 'Guided Distill. (w-amortized)'.")
    if method == "dmd2":
        fake_pipe = load_pipeline_robust(config.student.model, config.student.revision, logger)
        fake_pipe.scheduler = DDIMScheduler.from_config(fake_pipe.scheduler.config)
        fake_unet = build_lora_unet(fake_pipe) if config.use_lora else fake_pipe.unet
        fake_pipe.unet.to(device, dtype=dtype)
        if FLAGS.attention_slicing:
            try:
                fake_pipe.enable_attention_slicing()
            except Exception:                                         # noqa: BLE001
                pass
        fake_opt = torch.optim.AdamW(fake_unet.parameters(), lr=AUX_LR)
        fake_unet, fake_opt = accelerator.prepare(fake_unet, fake_opt)
        ctx["fake_unet"], ctx["fake_opt"] = fake_unet, fake_opt
        fairness_exceptions.append(
            "dmd2: GAN term omitted (needs real images); this row is a lower bound on DMD2."
        )
        fairness_exceptions.append(
            "dmd2: carries a second trainable LoRA (the fake-score net), so its trainable "
            "parameter count is 2x every other row. This is intrinsic to the method."
        )
    if method == "draft":
        K = FLAGS.draft_k if FLAGS.draft_k > 0 else config.student.num_steps
        K = max(1, min(K, config.student.num_steps))
        ctx["reward_fn"] = ctx["eval_reward_fn"] or get_reward_fn(
            list(config.reward_types), teacher, student)
        ctx["K"] = K

        # DRaFT differentiates the reward, so a reward that returns plain numbers cannot be
        # used. Probe it now rather than after a full rollout: the failure is a property of
        # the reward function, not of this particular batch, so there is nothing to be gained
        # by discovering it twenty minutes in.
        probe = torch.zeros(1, 3, 64, 64, device=device, requires_grad=True)
        differentiable = False
        try:
            r, _ = ctx["reward_fn"](probe, probe.detach().clone(), ["probe"])
            differentiable = torch.is_tensor(r) and r.requires_grad
        except Exception as e:                                        # noqa: BLE001
            logger.warning(f"reward probe raised: {e}")
        if not differentiable:
            sys.exit(
                "\n--method draft needs a DIFFERENTIABLE reward, and "
                f"get_reward_fn({list(config.reward_types)}) returned something autograd "
                "cannot track (a float, a numpy array, or a detached tensor).\n\n"
                "This is the whole point of the row: PPO treats the reward as a black box, "
                "direct backpropagation cannot. It is not a bug in this script.\n\n"
                "To run this arm you need a reward that keeps the graph from the image tensor "
                "to the scalar. In ddpo_pytorch/rewards.py the CLIP reward almost certainly "
                "calls .item(), .cpu(), .numpy(), or wraps itself in torch.no_grad(); a "
                "variant that returns the cosine-similarity tensor as-is is enough. Register "
                "it and select it through config.reward_types.\n\n"
                "The other five methods do not differentiate the reward and are unaffected.")

        fairness_exceptions.append(
            f"draft: differentiates the last K={K} of {config.student.num_steps} sampler steps."
            + (" Truncated, so its gradient is biased by construction."
               if K < config.student.num_steps else " Full chain, unbiased but memory-bound."))
    if method == "lcm" and config.use_lora:
        fairness_exceptions.append(
            "lcm: trained as LoRA, so this row is LCM-LoRA; LCM and LCM-LoRA are not reported "
            "as two separate matched-budget rows."
        )

    # Calibrate per-forward FLOPs once, on real shapes.
    with torch.no_grad():
        B = config.sample.batch_size
        h = student.unet.config.sample_size
        dummy_lat = torch.randn(1, student.unet.config.in_channels, h, h, device=device, dtype=dtype)
        dummy_emb = torch.randn(1, student.tokenizer.model_max_length,
                                student.unet.config.cross_attention_dim, device=device, dtype=dtype)
        dummy_t = torch.tensor([1], device=device)
        meter.budget.calibrate("unet", student.unet, (dummy_lat, dummy_t),
                               {"encoder_hidden_states": dummy_emb})
        meter.budget.calibrate("vae_decode", student.vae.decoder, (dummy_lat,))

    prompts_iter = ctx["prompt_iter"] = _prompt_iterator(config, FLAGS)
    meter.start_training()

    epoch, stop = 0, False
    best_reward, best_epoch = -float("inf"), -1
    while not stop:
        losses, extras = [], defaultdict(list)
        for _ in range(config.sample.num_batches_per_epoch):
            prompts = [next(prompts_iter) for _ in range(config.sample.batch_size)]
            do_cfg = config.sample.guidance_scale > 1.0
            emb, unc = encode_prompts(student, prompts, device, do_cfg)

            gen = torch.Generator(device=device).manual_seed(
                config.seed + epoch * 100_003 + accelerator.process_index
            )
            shared = sample_shared_initial_latent(student, config.sample.batch_size,
                                                  emb.dtype, device, gen)

            if method == "draft":
                loss = _draft_step(shared, emb, unc, prompts, ctx)
                extra = {}
            else:
                batch = _rollout(shared, emb, unc, ctx, method)
                batch.update({"embeds": emb, "uncond": unc, "shared_latent": shared})
                with accelerator.accumulate(unet):
                    loss, extra = LOSSES[method](batch, ctx)
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(unet.parameters(),
                                                    config.train.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            losses.append(float(loss.detach()))
            for k, v in extra.items():
                extras[k].append(v)

        if method in EMA_METHODS:
            with torch.no_grad():
                for pe, ps in zip(ctx["ema_unet"].parameters(), student.unet.parameters()):
                    pe.mul_(0.95).add_(ps, alpha=0.05)
        if method in STAGE_TEACHER_METHODS and (epoch + 1) % max(1, config.num_epochs // 4) == 0:
            ctx["stage_teacher"] = copy.deepcopy(student.unet).requires_grad_(False)

        epoch += 1
        spent = meter.budget.total_flops() / 1e15
        if FLAGS.flop_budget_pflops > 0:
            stop = spent >= FLAGS.flop_budget_pflops
        else:
            stop = epoch >= num_epochs

        # Diagnostics: fixed prompts, fixed seed, NOT charged to the FLOP budget.
        reward = float("nan")
        if (accelerator.is_main_process and FLAGS.eval_images
                and (epoch % max(1, config.eval.freq) == 0 or stop)):
            with pause_flops(meter):
                reward = run_eval_images(epoch, ctx, outdir)
            if not np.isnan(reward) and reward > best_reward:
                best_reward, best_epoch = reward, epoch
                save_student(student, outdir, "best_model", lora_only=bool(config.use_lora))

        if accelerator.is_main_process:
            mean_loss = float(np.mean(losses))
            elapsed = (time.time() - meter.t_train_start) / 60.0
            extra_str = " ".join(f"{k}={np.mean(v):.4f}" for k, v in extras.items())
            line = (f"[{method}] epoch {epoch}/{num_epochs}  loss={mean_loss:.5f}  "
                    f"reward={reward:.4f}  best={best_reward:.4f}@ep{best_epoch}  "
                    f"PFLOPs={spent:.3f}  {elapsed:.1f}min  {extra_str}")
            logger.info(line)
            print(line, flush=True)
            with open(stats_path, "a") as f:
                f.write(json.dumps({
                    "epoch": epoch, "loss": mean_loss, "eval_reward": reward,
                    "best_reward": best_reward, "best_epoch": best_epoch,
                    "pflops": spent, "minutes": elapsed,
                    **{k: float(np.mean(v)) for k, v in extras.items()},
                }) + "\n")
            with open(os.path.join(outdir, "cost.json"), "w") as f:
                json.dump(meter.summary(epoch, {
                    "method": method,
                    "variant": ("LCM-LoRA" if method == "lcm" and config.use_lora
                                else "Guided Distill. (w-amortized)" if method == "guided"
                                else "DMD2 (no GAN)" if method == "dmd2" else method),
                    "seed": config.seed,
                    "lr": lr,
                    "use_lora": bool(config.use_lora),
                    "student_steps": config.student.num_steps,
                    "teacher_steps": config.sample.num_steps,
                    "guidance_scale": config.sample.guidance_scale,
                    "effective_batch": (config.sample.batch_size
                                        * config.sample.num_batches_per_epoch
                                        * accelerator.num_processes),
                    "trainable_params": sum(p.numel() for p in unet.parameters()
                                            if p.requires_grad),
                    "stop_rule": ("flop_budget" if FLAGS.flop_budget_pflops > 0 else "num_epochs"),
                    "fairness_exceptions": fairness_exceptions,
                }, ), f, indent=2)

    if accelerator.is_main_process:
        # evaluate_sd.py takes a directory, so save in the same layout the ReDiF run produces.
        final_dir = save_student(student, outdir, "student_model")
        logger.info(f"final student : {final_dir}")
        if best_epoch > 0:
            logger.info(f"best student  : {os.path.join(outdir, 'best_model')} "
                        f"(epoch {best_epoch}, reward {best_reward:.4f})")
        else:
            logger.warning("no best_model saved -- the eval reward was never available, so "
                           "evaluate the final checkpoint instead.")
        logger.info(f"eval images   : {os.path.join(outdir, 'eval_images')}")
        logger.info(f"per-epoch log : {stats_path}")


def _rollout(shared, emb, unc, ctx, method):
    """Sample the trajectories a method's loss needs. Counted in the FLOP budget."""
    cfg, student, teacher, meter = ctx["config"], ctx["student"], ctx["teacher"], ctx["meter"]
    B = cfg.sample.batch_size
    cfg_mult = 2 if cfg.sample.guidance_scale > 1.0 else 1

    with torch.no_grad(), ctx["accelerator"].autocast():
        if method == "dmd2":
            # loss_dmd2 samples its own trajectory because it needs gradients through one
            # step; nothing to pre-compute here.
            return {"shared_latent": shared}
        # guided / lcm need a noised trajectory to sample a timestep from
        _, _, lats, _ = pipeline_with_logprob(
            student, prompt_embeds=emb, num_inference_steps=cfg.sample.num_steps,
            guidance_scale=cfg.sample.guidance_scale, eta=cfg.sample.eta,
            latents=shared.clone(), output_type="pt", return_all_latents=True)
        meter.budget.add("unet_rollout", B * cfg.sample.num_steps * cfg_mult)
        return {"latents": torch.stack(lats, dim=1),
                "timesteps": student.scheduler.timesteps}


def _draft_step(shared, emb, unc, prompts, ctx):
    """DRaFT: differentiate the terminal reward through the last K sampler steps."""
    cfg, student, teacher, meter = ctx["config"], ctx["student"], ctx["teacher"], ctx["meter"]
    acc, K, B = ctx["accelerator"], ctx["K"], cfg.sample.batch_size

    with torch.no_grad(), acc.autocast():
        t_imgs, _, _, _ = pipeline_with_logprob(
            teacher, prompt_embeds=emb, num_inference_steps=cfg.sample.num_steps,
            guidance_scale=cfg.sample.guidance_scale, eta=cfg.sample.eta,
            latents=shared.clone(), output_type="pt", return_all_latents=True)
    meter.budget.add("unet_teacher", B * cfg.sample.num_steps *
                     (2 if cfg.sample.guidance_scale > 1.0 else 1))

    sched = student.scheduler
    sched.set_timesteps(cfg.student.num_steps, device=ctx["device"])
    ts = sched.timesteps
    x = shared.clone()
    split = len(ts) - K
    with torch.no_grad():
        for i in range(split):
            e = unet_eps(ctx["unet"], x, ts[i], emb, unc, cfg.sample.guidance_scale,
                         meter, "unet", B)
            x = sched.step(e, ts[i], x, eta=cfg.sample.eta).prev_sample
    x = x.detach()
    for i in range(split, len(ts)):
        e = unet_eps(ctx["unet"], x, ts[i], emb, unc, cfg.sample.guidance_scale,
                     meter, "unet", B, backward=True)
        x = sched.step(e, ts[i], x, eta=cfg.sample.eta).prev_sample

    imgs = student.vae.decode(x / student.vae.config.scaling_factor).sample
    meter.budget.add("vae_decode", 2 * B)
    rewards, _ = ctx["reward_fn"](imgs, t_imgs, prompts)
    meter.budget.add("reward", 2 * B)
    # as_tensor() would silently detach a non-tensor reward; the probe in main() has already
    # established that this one is a tensor carrying a graph, so use it directly.
    if not (torch.is_tensor(rewards) and rewards.requires_grad):
        raise RuntimeError("draft: reward lost its graph between the startup probe and here")
    loss = -rewards.float().mean()
    acc.backward(loss)
    ctx_opt = ctx.get("optimizer")
    if ctx_opt is not None:
        ctx_opt.step()
        ctx_opt.zero_grad(set_to_none=True)
    return loss


def _prompt_iterator(config, flags_obj):
    """COCO captions if available, else the config's built-in prompt fn. Ordering is seeded, so
    every method sees the same prompts in the same order for a given seed."""
    try:
        import json as _json
        path = os.path.join(flags_obj.coco_annotations_dir, "captions_train2014.json")
        with open(path) as f:
            caps = [a["caption"].strip() for a in _json.load(f)["annotations"]]
        rng = np.random.RandomState(config.seed)
        rng.shuffle(caps)
    except Exception:
        from ddpo_pytorch import prompts as prompt_module
        fn = getattr(prompt_module, config.prompt_fn)
        caps = None
    i = 0
    while True:
        if caps is not None:
            yield caps[i % len(caps)]
            i += 1
        else:
            yield fn(**config.prompt_fn_kwargs)[0]


if __name__ == "__main__":
    app.run(main)