"""
Scenario-I baselines for the EDM / ImageNet-64 branch of ReDiF.

Every baseline here is trained under EXACTLY the setting `train_ppo_imagenet_edm.py` uses, because
this file imports that script and reuses its objects rather than re-deriving them: the same
(z_T, class) PairPool from the same --pool_seed/--num_pairs, the same cached teacher targets, the
same Karras schedule and student step count M, the same AdamW settings and grad-norm clipping, the
same FlopBudget accounting, and the same checkpoint payload so `eval_imagenet_edm.py` reads a
baseline checkpoint with no changes.

Every method trains the SAME object -- an EDM denoiser D_theta(x, sigma, class) initialised from
the teacher -- and differs only in the loss that moves it, so every student is sampled at
evaluation by the identical M-step deterministic sampler. CTM is the one exception; see below.

Implemented
-----------
    progressive   Progressive Distillation (Salimans & Ho, 2022), data-free variant.
    consistency   Consistency Distillation (Song et al., 2023) with an EMA target network.
    dmd           Distribution Matching Distillation (Yin et al., 2024).
    dmd2          Improved DMD: no regression loss, TTUR, GAN head, backward simulation.
    sid           Score identity Distillation (Zhou et al., 2024), Eq. (23).
    sida          SiD + the adversarial term of SiDA.
    ctm           Consistency Trajectory Models (Kim et al., 2024). PARTIAL -- read the warning in
                  `run_ctm` before putting its number in the paper.
    draft         Direct reward backpropagation (DRaFT / AlignProp style): the control for the RL
                  claim, identical reward to ReDiF, optimised by differentiating through the
                  unrolled sampler.

Deliberately NOT implemented: TFD
---------------------------------
TFD's drifting objective and anchor-margin coverage term are not specified precisely enough in
what is publicly available to reimplement without guessing. A silently-wrong baseline is worse
than no baseline. Use the official repository and point it at this pool via --dump_pool, which
writes the exact (z_T, class, teacher_image) triples so an external trainer consumes identical
data and is scored by the identical eval script.

Note on LoRA
------------
--lora_rank applies ONLY to the student/generator, i.e. the object being compared. Auxiliary
networks (the DMD/SiD fake-score network, the discriminator) are controlled by --aux_lora_rank,
which defaults to 0 (full training). The fake-score network tracks a distribution that moves
throughout training, so constraining it to a low-rank update would cripple DMD for a reason that
has nothing to do with the comparison. Holding the *student* parameterisation fixed is the
controlled comparison; handicapping the baseline's machinery is not.

Usage
-----
    python train_baselines_imagenet_edm.py --method dmd2 --student_steps 8 \
        --teacher_cache ./teacher_cache_in64.pt --pool_seed 1234 --num_pairs 1000 \
        --flop_budget_pflops 3.2 --lora_rank 16 --edm_repo /path/to/edm

    python eval_imagenet_edm.py --student_ckpt edm_baseline_logs/<run>/steps8/best.pt --ref real
"""

import argparse
import contextlib
import copy
import importlib.util
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))


def load_train_module(path):
    """Import the ReDiF training script so every shared object is literally the same code."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find the ReDiF training script at {path}. Pass --train_script explicitly; "
            "this file reuses its PairPool, teacher cache, RewardBank, LoRA and FlopBudget so that "
            "the baselines run under an identical setting."
        )
    spec = importlib.util.spec_from_file_location("redif_train", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["redif_train"] = mod
    spec.loader.exec_module(mod)
    return mod


T = None  # populated in main() once --train_script is known


# Per-method learning rates for a LoRA student. Distillation losses that regress onto a fixed
# target (progressive, consistency) tolerate a larger step than the ones whose target moves with an
# auxiliary network (dmd, sid), and reward backprop sits in between. These are the values used for
# the reported runs; --lr overrides them.
DEFAULT_LORA_LR = {
    "progressive": 3e-4,
    "consistency": 3e-4,
    "ctm": 2e-4,
    "dmd": 1e-4,
    "dmd2": 1e-4,
    "sid": 1e-4,
    "sida": 1e-4,
    "draft": 1e-4,
}
DEFAULT_FULL_LR = {k: 1e-5 for k in DEFAULT_LORA_LR}
DEFAULT_FULL_LR.update({"dmd": 2e-6, "dmd2": 2e-6, "sid": 2e-6, "sida": 2e-6})


# ================================================================================================
# Args
# ================================================================================================


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--train_script", type=str,
                   default=os.path.join(HERE, "train_ppo_imagenet_edm.py"),
                   help="Path to the ReDiF training script whose infrastructure is reused.")
    p.add_argument("--method", type=str, required=True,
                   choices=["progressive", "consistency", "ctm", "dmd", "dmd2", "sid", "sida",
                            "draft"])

    # --- models / shared with the ReDiF script (keep the defaults identical) -------------------
    p.add_argument("--teacher_pkl", type=str,
                   default="https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-imagenet-64x64-cond-adm.pkl")
    p.add_argument("--ckpt_dir", type=str, default="./checkpoints")
    p.add_argument("--edm_repo", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--teacher_fp16", type=int, default=1)
    p.add_argument("--student_fp16", type=int, default=0)

    p.add_argument("--student_steps", type=str, default="4,8")
    p.add_argument("--sigma_min", type=float, default=0.002)
    p.add_argument("--sigma_max", type=float, default=80.0)
    p.add_argument("--rho", type=float, default=7.0)
    p.add_argument("--teacher_steps", type=int, default=256)

    # --- pool / teacher cache -----------------------------------------------------------------
    p.add_argument("--num_pairs", type=int, default=1000)
    p.add_argument("--num_classes_used", type=int, default=1000)
    p.add_argument("--pool_seed", type=int, default=1234,
                   help="MUST match the ReDiF run, otherwise the cached teacher images do not "
                        "correspond to the latents rebuilt here.")
    p.add_argument("--teacher_cache", type=str, default="./teacher_cache_in64.pt")
    p.add_argument("--precompute_batch", type=int, default=64)
    p.add_argument("--overwrite_cache", type=int, default=0)
    p.add_argument("--reuse_cache_pool", type=int, default=1)
    p.add_argument("--online_teacher", type=int, default=0)
    p.add_argument("--dump_pool", type=str, default="",
                   help="Write (latents, classes, teacher_images) to this .pt and exit, to feed an "
                        "external baseline implementation the identical data.")

    # --- optimisation (defaults mirror the ReDiF script) --------------------------------------
    p.add_argument("--num_epochs", type=int, default=20)
    p.add_argument("--sample_batch_size", type=int, default=16)
    p.add_argument("--num_batches_per_epoch", type=int, default=4)
    p.add_argument("--train_batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.0,
                   help="0 = use the per-method default for the chosen parameterisation "
                        "(see DEFAULT_LORA_LR / DEFAULT_FULL_LR at the top of this file).")
    p.add_argument("--aux_lr", type=float, default=0.0,
                   help="Learning rate for the fake-score network and discriminator. 0 = 3e-4 for "
                        "a LoRA aux net, 1e-5 for a fully trained one.")
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--adam_beta1", type=float, default=0.9)
    p.add_argument("--adam_beta2", type=float, default=0.999)
    p.add_argument("--adam_eps", type=float, default=1e-8)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--allow_tf32", type=int, default=1)
    p.add_argument("--seed", type=int, default=24)

    # --- parameterisation ---------------------------------------------------------------------
    p.add_argument("--lora_rank", type=int, default=0,
                   help="LoRA rank for the STUDENT/GENERATOR only. Set it to whatever the ReDiF "
                        "run used so the trainable-parameter axis is held fixed.")
    p.add_argument("--lora_alpha", type=float, default=0)
    p.add_argument("--lora_targets", type=str, default="qkv|proj|affine")
    p.add_argument("--aux_lora_rank", type=int, default=0)

    # --- matched-budget control ---------------------------------------------------------------
    p.add_argument("--flop_budget_pflops", type=float, default=0.0,
                   help="Stop once cumulative training PFLOPs exceed this. 0 = run --num_epochs. "
                        "This implements the matched-budget protocol: give every method the same "
                        "number here, not the same epochs.")
    p.add_argument("--wall_budget_min", type=float, default=0.0)
    p.add_argument("--count_flops", type=int, default=1)

    # --- progressive distillation --------------------------------------------------------------
    p.add_argument("--pd_start_steps", type=int, default=64)
    p.add_argument("--pd_loss", type=str, default="snr_trunc", choices=["l2", "snr_trunc"])

    # --- consistency distillation ---------------------------------------------------------------
    p.add_argument("--cd_ema", type=float, default=0.95)
    p.add_argument("--cd_metric", type=str, default="lpips", choices=["lpips", "l2", "huber"])
    p.add_argument("--cd_num_sigmas", type=int, default=40)
    p.add_argument("--cd_solver", type=str, default="heun", choices=["euler", "heun"])

    # --- CTM ------------------------------------------------------------------------------------
    p.add_argument("--ctm_num_sigmas", type=int, default=40,
                   help="Discretisation N of the CTM training grid, independent of M.")
    p.add_argument("--ctm_metric", type=str, default="lpips", choices=["lpips", "l2", "huber"])
    p.add_argument("--ctm_dsm_weight", type=float, default=1.0,
                   help="Weight of the auxiliary denoising-score-matching term. CTM needs it to "
                        "keep the s=t diagonal well behaved.")
    p.add_argument("--ctm_gan_weight", type=float, default=0.0,
                   help="CTM's third objective. Left OFF by default -- see the warning in run_ctm. "
                        "Turning it on without the paper's schedule is how this baseline goes "
                        "silently wrong.")
    p.add_argument("--ctm_max_jump", type=int, default=0,
                   help="Largest teacher-grid jump (t -> s) sampled during training. 0 = unlimited.")
    p.add_argument("--ctm_s_emb_dim", type=int, default=0,
                   help="Width of the target-time embedding. 0 = infer from the network's noise "
                        "embedding.")

    # --- DMD / DMD2 -----------------------------------------------------------------------------
    p.add_argument("--dmd_fake_updates", type=int, default=5)
    p.add_argument("--dmd_reg_weight", type=float, default=0.25)
    p.add_argument("--dmd_gan_weight", type=float, default=1e-3)
    p.add_argument("--dmd_guidance", type=float, default=1.0)
    p.add_argument("--dmd_sigma_lo", type=float, default=0.02)
    p.add_argument("--dmd_sigma_hi", type=float, default=80.0)
    p.add_argument("--disc_layer_regex", type=str, default=r"model\.enc\.")
    p.add_argument("--disc_lr_mult", type=float, default=1.0)

    # --- SiD / SiDA -----------------------------------------------------------------------------
    p.add_argument("--sid_alpha", type=float, default=1.2,
                   help="alpha in SiD Eq. (23). The paper's ImageNet-64 number (FID 1.524) uses "
                        "1.2. Report which value you used -- it is not a free hyperparameter.")
    p.add_argument("--sid_fake_updates", type=int, default=1)
    p.add_argument("--sid_weight", type=str, default="dmd_norm", choices=["dmd_norm", "sigma4"])
    p.add_argument("--sid_gan_weight", type=float, default=1e-2)
    p.add_argument("--sid_sigma_lo", type=float, default=0.02)
    p.add_argument("--sid_sigma_hi", type=float, default=80.0)

    # --- DRaFT ------------------------------------------------------------------------------------
    p.add_argument("--draft_k", type=int, default=1,
                   help="DRaFT-K: backpropagate through the last K sampler steps only. Report the "
                        "value used -- it is the memory knob that makes this arm fit on one GPU.")
    p.add_argument("--draft_eta", type=float, default=0.0)

    # --- reward (shared with ReDiF) --------------------------------------------------------------
    p.add_argument("--reward_fn", type=str, default="clip+dino")
    p.add_argument("--reward_weights", type=str, default=None)
    p.add_argument("--clip_model", type=str, default="openai/clip-vit-base-patch32")
    p.add_argument("--dino_model", type=str, default="vit_base_patch16_dinov3.lvd1689m")
    p.add_argument("--dino_tokens", type=str, default="patch", choices=["patch", "cls"])
    p.add_argument("--perception_model", type=str, default="vit_pe_core_base_patch16_224.fb")
    p.add_argument("--reward_resolution", type=int, default=224)
    p.add_argument("--lpips_resolution", type=int, default=64)
    p.add_argument("--kl_bins", type=int, default=32)

    # --- logging / io ---------------------------------------------------------------------------
    p.add_argument("--output_dir", type=str, default="./edm_baseline_logs",
                   help="Root for every baseline run on this branch.")
    p.add_argument("--run_name", type=str, default="",
                   help="Leaf directory name. Empty = built from the method and the "
                        "hyperparameters that distinguish runs.")
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--num_checkpoint_limit", type=int, default=5)
    p.add_argument("--resume_from", type=str, default="")
    p.add_argument("--sample_every", type=int, default=1)
    p.add_argument("--eval_reward_n", type=int, default=64,
                   help="Held-out pairs for the deterministic eval_reward logged every epoch. "
                        "These indices are EXCLUDED from training sampling.")
    p.add_argument("--eval_seed", type=int, default=12345)
    p.add_argument("--unique_run_dir", type=int, default=1)
    p.add_argument("--plot_band", type=str, default="std", choices=["sem", "std", "none"])
    p.add_argument("--use_wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="redif-edm-baselines")

    return p.parse_args()


def build_run_name(args, num_steps=None):
    """Directory name that identifies the method and every hyperparameter that varies across runs."""
    parts = [args.method,
             f"M{num_steps}" if num_steps is not None else None,
             f"lr{args.lr:g}",
             f"lora{args.lora_rank}" if args.lora_rank > 0 else "full",
             f"bs{args.sample_batch_size}x{args.num_batches_per_epoch}",
             f"acc{args.grad_accum}",
             f"seed{args.seed}"]
    if args.method == "progressive":
        parts.append(f"pd{args.pd_start_steps}")
    if args.method == "consistency":
        parts += [f"ema{args.cd_ema:g}", args.cd_metric]
    if args.method == "ctm":
        parts += [f"N{args.ctm_num_sigmas}", args.ctm_metric,
                  f"dsm{args.ctm_dsm_weight:g}", f"gan{args.ctm_gan_weight:g}"]
    if args.method in ("dmd", "dmd2"):
        parts += [f"nfake{args.dmd_fake_updates}", f"reg{args.dmd_reg_weight:g}",
                  f"gan{args.dmd_gan_weight:g}"]
    if args.method in ("sid", "sida"):
        parts += [f"a{args.sid_alpha:g}", args.sid_weight,
                  f"gan{args.sid_gan_weight:g}" if args.method == "sida" else None]
    if args.method == "draft":
        parts += [f"K{args.draft_k}", f"eta{args.draft_eta:g}",
                  args.reward_fn.replace("+", "-")]
    return "_".join(str(x) for x in parts if x)


# ================================================================================================
# Small shared helpers
# ================================================================================================


def denoise(net, x, sigma, labels):
    """D_theta(x, sigma, class). `sigma` may be a scalar or a [B] tensor."""
    s = T._as_batch(sigma, x)
    return net(x, s, labels)


def euler_x0_target(x_from, x_to, sigma_from, sigma_to):
    """Invert one Euler step: which x0 prediction would move x_from to x_to?

        x_to = x_from + (sigma_to - sigma_from) * (x_from - D) / sigma_from
     => D    = x_from - sigma_from * (x_to - x_from) / (sigma_to - sigma_from)
    """
    return x_from - sigma_from * (x_to - x_from) / (sigma_to - sigma_from)


@torch.no_grad()
def teacher_ode_step(net, x, sigma_from, sigma_to, labels, solver="heun"):
    """One deterministic ODE step from sigma_from to sigma_to."""
    d_cur = (x - denoise(net, x, sigma_from, labels)) / sigma_from
    x_next = x + (sigma_to - sigma_from) * d_cur
    if solver == "heun" and sigma_to > 0:
        d_next = (x_next - denoise(net, x_next, sigma_to, labels)) / sigma_to
        x_next = x + (sigma_to - sigma_from) * 0.5 * (d_cur + d_next)
    return x_next


def generator_sample(net, z, labels, sigmas, grad_step=None, return_nfe=False):
    """DMD-style multi-step generator (DMD2 'backward simulation').

    `grad_step`: index of the step that carries gradients. Steps 0..grad_step-1 are simulated
    under no_grad and the trajectory is DETACHED between steps, so memory is independent of M;
    the loop then STOPS at `grad_step` and returns the x0 that step produced.

    Stopping there is not an optimisation, it is what makes the objective differentiable. The
    trajectory is cut by `.detach()` after every step, so if the loop ran on past `grad_step` the
    returned x0 would come out of the *last* (no_grad) step and carry no graph at all -- which is
    exactly the "element 0 of tensors does not require grad and does not have a grad_fn" that
    loss.backward() then raises for every grad_step != M-1. This early stop is also the standard
    DMD2 backward-simulation training step: pick a step, simulate the student up to it, take the
    x0 it predicts, and apply the distribution-matching loss to that sample.

    `grad_step=None` runs the whole M-step trajectory and inherits the caller's grad mode (so it
    builds no graph at all when called inside `torch.no_grad()`).

    Returns x0, or (x0, nfe) with `return_nfe=True`, where `nfe` is the number of denoiser
    evaluations actually performed -- the caller needs it for honest FLOP accounting.
    """
    n = len(sigmas) - 1
    last = (n - 1) if grad_step is None else int(max(0, min(int(grad_step), n - 1)))
    x = z * sigmas[0]
    x0 = None
    for i in range(last + 1):
        s_cur = float(sigmas[i])
        want_grad = (grad_step is None) or (i == last)
        # nullcontext, NOT enable_grad: enable_grad would override an ambient torch.no_grad() at
        # the call site and silently build a full M-step graph during the fake-score update.
        ctx = contextlib.nullcontext() if want_grad else torch.no_grad()
        with ctx:
            x0 = denoise(net, x, s_cur, labels)
        if i < last:
            s_next = float(sigmas[i + 1])
            x = (x0 + torch.randn_like(x0) * s_next).detach()
    if (grad_step is not None and torch.is_grad_enabled() and not x0.requires_grad):
        raise RuntimeError(
            "generator_sample() produced a sample with no autograd graph. The generator has no "
            "trainable parameters -- check --lora_targets / --lora_rank."
        )
    return (x0, last + 1) if return_nfe else x0


def student_sample_eta(net, latents, labels, sigmas, eta=0.0):
    """Identical to the ReDiF script's deterministic evaluation sampler."""
    return T.student_sample_det(net, latents, labels, sigmas, eta=eta)


def build_student(base_net, args, device, rank, alpha, targets, tag):
    """Teacher-initialised copy, optionally LoRA-wrapped. Returns (net, trainable_params)."""
    net = copy.deepcopy(base_net).to(device).eval().requires_grad_(True)
    if rank > 0:
        names = T.apply_lora(net, rank, alpha or rank, targets)
        net.to(device)
        net.requires_grad_(False)
        trainable = []
        for n, prm in net.named_parameters():
            keep = n.endswith(".A") or n.endswith(".B")
            prm.requires_grad_(keep)
            if keep:
                trainable.append(prm)
        if not trainable:
            raise ValueError(f"--lora_targets '{targets}' matched no wrappable modules in {tag}.")
        print(f"[{tag}] LoRA rank {rank} on {len(names)} modules")
    else:
        trainable = list(net.parameters())
    n_tr = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in net.parameters())
    print(f"[{tag}] trainable {n_tr / 1e6:.1f}M / {n_all / 1e6:.1f}M ({100 * n_tr / n_all:.1f}%)")
    return net, trainable


class FreezeParams:
    """Context manager: run a module's forward with its parameters temporarily excluded from the
    autograd graph, while still letting gradients flow to the *inputs*.

    SiD needs d f_psi / d x_t during the generator step, but not d L / d psi. Without this the
    generator backward allocates and fills gradient buffers for a whole extra UNet every step.
    """

    def __init__(self, params):
        self.params = [p for p in params if p.requires_grad]

    def __enter__(self):
        for p in self.params:
            p.requires_grad_(False)
        return self

    def __exit__(self, *exc):
        for p in self.params:
            p.requires_grad_(True)
        return False


class FeatureTap:
    """Capture the output of one submodule, for the discriminator head."""

    def __init__(self, net, regex):
        names = [n for n, _ in net.named_modules() if re.search(regex, n)]
        if not names:
            raise ValueError(f"--disc_layer_regex '{regex}' matched nothing.")
        self.name = names[-1]
        self.feat = None
        net.get_submodule(self.name).register_forward_hook(self._hook)
        print(f"[disc] tapping features from '{self.name}'")

    def _hook(self, module, inp, out):
        self.feat = out if torch.is_tensor(out) else out[0]


class DiscHead(torch.nn.Module):
    """Small conv head on the fake-score network's bottleneck features (DMD2, Sec. 3.2)."""

    def __init__(self, ch):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.GroupNorm(min(32, ch), ch),
            torch.nn.SiLU(),
            torch.nn.Conv2d(ch, ch, 3, stride=2, padding=1),
            torch.nn.SiLU(),
            torch.nn.Conv2d(ch, ch, 3, stride=2, padding=1),
            torch.nn.SiLU(),
            torch.nn.AdaptiveAvgPool2d(1),
            torch.nn.Flatten(),
            torch.nn.Linear(ch, 1),
        )

    def forward(self, feat):
        return self.net(feat.float()).squeeze(-1)


# ================================================================================================
# Run harness -- identical logging / checkpointing / budget bookkeeping for every method
# ================================================================================================


class BaselineRun:
    """Everything that must be identical across methods so the comparison is about the loss only."""

    def __init__(self, args, num_steps, pool, teacher_images, reward_fn, device):
        self.args, self.num_steps, self.pool = args, num_steps, pool
        self.teacher_images, self.reward_fn, self.device = teacher_images, reward_fn, device

        leaf = args.run_name or build_run_name(args)
        self.run_dir = T.unique_run_dir(
            os.path.join(args.output_dir, leaf, f"steps{num_steps}"),
            enabled=bool(args.unique_run_dir) and not args.resume_from)
        os.makedirs(self.run_dir, exist_ok=True)
        print(f"[run {args.method} steps={num_steps}] -> {os.path.abspath(self.run_dir)}")
        with open(os.path.join(self.run_dir, "config.json"), "w") as f:
            json.dump({**vars(args), "num_steps": num_steps}, f, indent=2)

        self.sigmas = T.karras_sigmas(num_steps + 1, args.sigma_min, args.sigma_max, args.rho,
                                      device, end_at_sigma_min=True)
        self.budget = T.FlopBudget(enabled=bool(args.count_flops))
        self.history = defaultdict(list)
        self.best, self.best_epoch, self.periodic = -float("inf"), None, []
        self.t0 = time.time()
        self.peak_vram_gb = 0.0
        # Same meter as the ReDiF script, so peak VRAM / GPU-hours are measured identically.
        self.meter = T.ComputeMeter(device)
        self.extra_meta = {}

        # Held-out pairs are excluded from training sampling; see `train_idx`.
        n_ev = min(args.eval_reward_n, max(pool.n - 1, 0))
        self.eval_idx = torch.arange(pool.n - n_ev, pool.n) if n_ev > 0 else None
        self.train_idx = torch.arange(0, pool.n - n_ev) if n_ev > 0 else torch.arange(0, pool.n)
        if len(self.train_idx) < 1:
            raise ValueError("--eval_reward_n leaves no training pairs.")

        self.wandb_run = None
        if args.use_wandb:
            import wandb
            self.wandb_run = wandb.init(project=args.wandb_project, name=leaf + f"_steps{num_steps}",
                                        config={**vars(args), "num_steps": num_steps}, reinit=True)

    # -- sampling from the TRAIN split only -----------------------------------------------------

    def sample_batch(self, label_dim, size=None):
        n = size or self.args.sample_batch_size
        sel = torch.randint(0, len(self.train_idx), (n,))
        idx = self.train_idx[sel]
        lat, cls = self.pool.batch(idx)
        labels = T.one_hot_labels(cls, label_dim, self.device)
        return idx, lat.to(self.device), cls, labels

    # -- budget ---------------------------------------------------------------------------------

    def calibrate(self, student, extra_nets=()):
        if not self.budget.enabled:
            return
        ref = student.net if hasattr(student, "net") else student
        probe_x = torch.zeros(1, ref.img_channels, ref.img_resolution, ref.img_resolution,
                              device=self.device)
        probe_s = torch.full((1,), 1.0, device=self.device)
        probe_l = T.one_hot_labels(torch.zeros(1, dtype=torch.long), ref.label_dim, self.device)
        self.budget.calibrate("unet", ref, (probe_x, probe_s, probe_l))
        for name, net in extra_nets:
            n = net.net if hasattr(net, "net") else net
            self.budget.calibrate(name, n, (probe_x, probe_s, probe_l))
        self.reward_fn.flops_per_image(self.budget)
        # Charge the one-off teacher cache exactly as the ReDiF script does, so both sides of the
        # comparison pay for it.
        if self.teacher_images is not None:
            self.budget.add("unet", len(self.teacher_images) * (2 * self.args.teacher_steps - 1))

    def pflops(self):
        return self.budget.total_flops() / 1e15

    def over_budget(self):
        a = self.args
        if a.flop_budget_pflops > 0 and self.pflops() >= a.flop_budget_pflops:
            print(f"[budget] {self.pflops():.3f} PFLOPs >= {a.flop_budget_pflops} -- stopping.")
            return True
        if a.wall_budget_min > 0 and (time.time() - self.t0) / 60 >= a.wall_budget_min:
            print("[budget] wall-clock budget reached -- stopping.")
            return True
        return False

    # -- per-epoch bookkeeping ------------------------------------------------------------------

    def epoch_start(self):
        self.meter.epoch_start()
        self._epoch_t0 = time.time()

    @torch.no_grad()
    def eval_reward(self, student):
        """Deterministic held-out reward. Same pairs, same eta=0, same reward as the ReDiF run."""
        if self.eval_idx is None:
            return {}
        student.eval()
        vals = []
        for start in range(0, len(self.eval_idx), self.args.sample_batch_size):
            idx = self.eval_idx[start:start + self.args.sample_batch_size]
            lat, cls = self.pool.batch(idx)
            labels = T.one_hot_labels(cls, self._label_dim(student), self.device)
            imgs = self.sample_for_eval(student, lat.to(self.device), labels)
            self.budget.add("unet", imgs.shape[0] * self.num_steps, is_nfe=True)
            r, _ = self.reward_fn(imgs, self.teacher_images[idx], classes=cls)
            self.budget.add("reward", 2 * imgs.shape[0])
            vals.append(r)
        return {"eval_reward": float(torch.cat(vals).mean())}

    @staticmethod
    def _label_dim(student):
        return (student.net if hasattr(student, "net") else student).label_dim

    def sample_for_eval(self, student, latents, labels):
        """Overridden by CTM, which does not share the EDM sampler."""
        return student_sample_eta(student, latents, labels, self.sigmas, eta=0.0)

    def log_epoch(self, epoch, student, optimizer, stats):
        a = self.args
        # log_epoch is called right after the method's optimisation loop: everything before this
        # line is training time, the held-out eval below is not.
        self.meter.train_end()
        log = {"epoch": epoch, "method": a.method, "num_steps": self.num_steps,
               "pflops": self.pflops(), "wall_min": (time.time() - self.t0) / 60,
               "student_nfe_images": self.budget.nfe,
               **{k: float(np.mean(v)) if isinstance(v, list) else float(v)
                  for k, v in stats.items()}}
        log.update(self.eval_reward(student))
        # Peak VRAM (allocated + reserved), epoch / cumulative GPU-hours -- see T.ComputeMeter.
        log.update(self.meter.epoch_end())
        self.peak_vram_gb = log["peak_vram_gb_run"]
        log["drift"] = (T.lora_drift(student.net if hasattr(student, "net") else student)
                        if a.lora_rank > 0 else None)

        print(json.dumps(log), flush=True)
        with open(os.path.join(self.run_dir, "log.jsonl"), "a") as f:
            f.write(json.dumps(log) + "\n")
        if self.wandb_run is not None:
            self.wandb_run.log(log, step=epoch)

        for key in ("epoch", "loss", "eval_reward"):
            self.history[key].append(log.get(key))
        self.history["reward_mean"].append(log.get("eval_reward"))
        self.history["n_samples"].append(a.sample_batch_size * a.num_batches_per_epoch)
        self.history["drift"].append(log.get("drift"))
        self.history["drift_label"].append("LoRA delta / base weight norm" if a.lora_rank > 0
                                           else "Parameter drift (RMS, relative)")

        if a.sample_every and (epoch % a.sample_every == 0):
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            torch.manual_seed(a.eval_seed)
            with torch.no_grad():
                idx = torch.arange(0, min(16, self.pool.n))
                lat, cls = self.pool.batch(idx)
                labels = T.one_hot_labels(cls, self._label_dim(student), self.device)
                imgs = self.sample_for_eval(student, lat.to(self.device), labels)
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            T.save_grid(imgs, os.path.join(self.run_dir, f"student_ep{epoch:04d}.png"))

        # Checkpoint payload is byte-for-byte compatible with eval_imagenet_edm.py.
        state = (student.net if hasattr(student, "net") else student).state_dict()
        meta = {"epoch": epoch, "num_steps": self.num_steps, "sigmas": self.sigmas.cpu(),
                "lora_rank": a.lora_rank, "lora_alpha": a.lora_alpha,
                "lora_targets": a.lora_targets, "method": a.method,
                "reward_mean": log.get("eval_reward"), "eval_reward": log.get("eval_reward"),
                "pflops": log["pflops"], "wall_min": log["wall_min"],
                **self.meter.totals(), "peak_vram_gb": self.peak_vram_gb,
                "args": vars(a), **self.extra_meta}
        best_payload = {"model": state, **meta}
        payload = {**best_payload, "optimizer": optimizer.state_dict()}
        torch.save(payload, os.path.join(self.run_dir, "last.pt"))

        select_on = log.get("eval_reward")
        if select_on is not None and select_on > self.best:
            self.best, self.best_epoch = select_on, epoch
            torch.save(best_payload, os.path.join(self.run_dir, "best.pt"))
            print(f"[ckpt] new best at epoch {epoch} (eval_reward={select_on:.4f})")

        try:
            T.save_training_curves(self.run_dir, self.history,
                                   T.short_reward_label(self.reward_fn.terms),
                                   self.best_epoch, band=a.plot_band)
        except Exception as e:
            print(f"[warn] curves: {e}")

        if self.budget.enabled:
            with open(os.path.join(self.run_dir, "flops.json"), "w") as f:
                json.dump(self.budget.summary(epoch), f, indent=2)

        # Periodic snapshots are named by the number of COMPLETED epochs: with --save_every 20 and
        # --num_epochs 200 they are student_ep0020.pt ... student_ep0200.pt (epoch index 19 ... 199).
        # The old `epoch % save_every == 0` rule saved epoch indices 0, 20, ..., 180 and so never
        # kept the final model. Weights only (no AdamW state): these are for FID curves, and
        # last.pt still carries the optimizer for --resume_from.
        done = epoch + 1
        if a.save_every and (done % a.save_every == 0):
            ck = os.path.join(self.run_dir, f"student_ep{done:04d}.pt")
            torch.save({**best_payload, "epochs_done": done}, ck)
            # Same numbers as the checkpoint's own metadata, in a 1 KB file next to it, so the
            # compute cost of a snapshot can be read without loading a 1.2 GB .pt.
            save_ckpt_cost(ck, done, a.method, self.num_steps, log)
            self.periodic.append(ck)
            while len(self.periodic) > a.num_checkpoint_limit:
                old = self.periodic.pop(0)
                if os.path.exists(old):
                    os.remove(old)

    def finish(self):
        comp = self.meter.finish()
        summary = {"method": self.args.method, "num_steps": self.num_steps,
                   "best_eval_reward": self.best, "best_epoch": self.best_epoch,
                   "pflops": self.pflops(), "wall_min": (time.time() - self.t0) / 60,
                   "peak_vram_gb": self.peak_vram_gb, **comp,
                   "run_dir": os.path.abspath(self.run_dir)}
        with open(os.path.join(self.run_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        if self.wandb_run is not None:
            self.wandb_run.finish()
        print(f"[done] {self.args.method} steps={self.num_steps}: best eval_reward {self.best:.4f}, "
              f"{summary['pflops']:.3f} PFLOPs, {summary['wall_min']:.1f} min, "
              f"peak {summary['peak_vram_gb']:.1f} GB allocated / "
              f"{comp['peak_vram_reserved_gb_run']:.1f} GB reserved, "
              f"{comp['gpu_hours_train']:.2f} GPU-h training ({comp['gpu_hours']:.2f} total) "
              f"-> {self.run_dir}/best.pt")


def save_ckpt_cost(ckpt_path, epochs_done, method, num_steps, log):
    """Per-checkpoint compute record: <checkpoint>.cost.json (see T.ComputeMeter for the fields)."""
    keys = ("pflops", "wall_min", "gpu_hours", "gpu_hours_train", "peak_vram_gb",
            "peak_vram_reserved_gb", "peak_vram_gb_run", "peak_vram_reserved_gb_run",
            "num_gpus", "gpu_name", "student_nfe_images", "eval_reward", "loss")
    rec = {"checkpoint": os.path.basename(ckpt_path), "method": method, "num_steps": num_steps,
           "epochs_done": epochs_done, **{k: log.get(k) for k in keys if k in log}}
    with open(os.path.splitext(ckpt_path)[0] + ".cost.json", "w") as f:
        json.dump(rec, f, indent=2)


def make_optimizer(args, params, lr=None):
    return torch.optim.AdamW(params, lr=lr if lr is not None else args.lr,
                             betas=(args.adam_beta1, args.adam_beta2),
                             weight_decay=args.weight_decay, eps=args.adam_eps)


def metric_fn(kind, device):
    """Distance used by the consistency-style methods."""
    if kind == "lpips":
        import lpips as lpips_lib
        net = lpips_lib.LPIPS(net="vgg").to(device).eval().requires_grad_(False)
        return lambda a, b: net(a.clamp(-1, 1), b.clamp(-1, 1)).mean()
    if kind == "l2":
        return lambda a, b: F.mse_loss(a, b)

    def huber(a, b):
        c = 0.001 * math.sqrt(a[0].numel())
        return (torch.sqrt(((a - b) ** 2).flatten(1).sum(-1) + c ** 2) - c).mean()
    return huber


# ================================================================================================
# Method 1 -- Progressive Distillation (Salimans & Ho, 2022)
# ================================================================================================


def run_progressive(args, num_steps, base_net, pool, teacher_images, reward_fn, device):
    """Recursive halving, data-free: x0 is drawn from the teacher's own cached samples.

    Epochs are divided evenly over the stages so the TOTAL budget matches the single-stage methods.
    That is the main reason PD is expensive at a fixed budget, and that fact belongs in the table
    rather than being hidden by giving it extra epochs.
    """
    run = BaselineRun(args, num_steps, pool, teacher_images, reward_fn, device)

    stages = []
    n = args.pd_start_steps
    while n > num_steps:
        stages.append((n, max(n // 2, num_steps)))
        n = max(n // 2, num_steps)
    if not stages:
        stages = [(2 * num_steps, num_steps)]
    print(f"[pd] stages (teacher_steps -> student_steps): {stages}")

    stage_teacher = copy.deepcopy(base_net).to(device).eval().requires_grad_(False)
    student, trainable = build_student(base_net, args, device, args.lora_rank, args.lora_alpha,
                                       args.lora_targets, "pd-student")
    run.calibrate(student)
    optimizer = make_optimizer(args, trainable)

    # Split --num_epochs over the stages; the remainder goes to the LAST stage so the total is
    # exactly --num_epochs (200 // 3 stages would otherwise stop at 198 and never write ep0200).
    epochs_per_stage = max(1, args.num_epochs // len(stages))
    stage_epochs = [epochs_per_stage] * len(stages)
    stage_epochs[-1] += max(0, args.num_epochs - epochs_per_stage * len(stages))
    epoch, stop = 0, False
    for stage_i, (n_teacher, n_student) in enumerate(stages):
        if stop:
            break
        run.extra_meta["pd_stage"] = stage_i
        run.extra_meta["pd_stage_student_steps"] = n_student
        t_sigmas = T.karras_sigmas(n_teacher + 1, args.sigma_min, args.sigma_max, args.rho,
                                   device, end_at_sigma_min=True)
        print(f"[pd] stage {stage_i + 1}/{len(stages)}: {n_teacher} -> {n_student} steps")

        for _ in range(stage_epochs[stage_i]):
            if run.over_budget():
                stop = True
                break
            run.epoch_start()
            student.train()
            losses = []
            for _ in range(args.num_batches_per_epoch):
                idx, _, cls, labels = run.sample_batch(student.label_dim)
                x0 = (T.to_unit(teacher_images[idx]).to(device) * 2 - 1)

                i = torch.randint(0, (len(t_sigmas) - 2) // 2, (1,)).item() * 2
                s_i, s_h, s_j = float(t_sigmas[i]), float(t_sigmas[i + 1]), float(t_sigmas[i + 2])

                x_i = x0 + s_i * torch.randn_like(x0)
                with torch.no_grad():
                    x_h = teacher_ode_step(stage_teacher, x_i, s_i, s_h, labels, "euler")
                    x_j = teacher_ode_step(stage_teacher, x_h, s_h, s_j, labels, "euler")
                    run.budget.add("unet", 2 * x0.shape[0])
                    target = euler_x0_target(x_i, x_j, s_i, s_j)

                optimizer.zero_grad(set_to_none=True)
                acc = max(1, args.grad_accum)
                mb = max(1, x0.shape[0] // acc)
                for k in range(acc):
                    sl = slice(k * mb, (k + 1) * mb)
                    if sl.start >= x0.shape[0]:
                        break
                    pred = denoise(student, x_i[sl], s_i, labels[sl])
                    run.budget.add("unet", pred.shape[0], backward=True)
                    w = max(1.0 / (s_i ** 2), 1.0) if args.pd_loss == "snr_trunc" else 1.0
                    loss = w * F.mse_loss(pred, target[sl])
                    (loss / acc).backward()
                    losses.append(float(loss))
                torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                optimizer.step()

            run.log_epoch(epoch, student, optimizer,
                          {"loss": losses, "stage": stage_i, "stage_teacher_steps": n_teacher})
            epoch += 1

        stage_teacher = copy.deepcopy(student).eval().requires_grad_(False)

    run.finish()


# ================================================================================================
# Method 2 -- Consistency Distillation (Song et al., 2023)
# ================================================================================================


def run_consistency(args, num_steps, base_net, pool, teacher_images, reward_fn, device):
    """Self-consistency along the teacher's PF-ODE, with an EMA target network.

    The consistency function is the EDM denoiser itself: D_theta(x, sigma) is already an x0
    predictor and its preconditioning gives c_skip -> 1 as sigma -> sigma_min, which is the
    boundary condition the CM paper requires.
    """
    run = BaselineRun(args, num_steps, pool, teacher_images, reward_fn, device)

    teacher = copy.deepcopy(base_net).to(device).eval().requires_grad_(False)
    student, trainable = build_student(base_net, args, device, args.lora_rank, args.lora_alpha,
                                       args.lora_targets, "cd-student")
    target_net = copy.deepcopy(student).to(device).eval().requires_grad_(False)
    run.calibrate(student)
    optimizer = make_optimizer(args, trainable)

    cd_sigmas = T.karras_sigmas(args.cd_num_sigmas + 1, args.sigma_min, args.sigma_max, args.rho,
                                device, end_at_sigma_min=True)
    distance = metric_fn(args.cd_metric, device)

    for epoch in range(args.num_epochs):
        if run.over_budget():
            break
        run.epoch_start()
        student.train()
        losses = []
        for _ in range(args.num_batches_per_epoch):
            idx, _, cls, labels = run.sample_batch(student.label_dim)
            x0 = (T.to_unit(teacher_images[idx]).to(device) * 2 - 1)

            n = torch.randint(0, len(cd_sigmas) - 1, (1,)).item()
            s_hi, s_lo = float(cd_sigmas[n]), float(cd_sigmas[n + 1])

            x_hi = x0 + s_hi * torch.randn_like(x0)
            with torch.no_grad():
                x_lo = teacher_ode_step(teacher, x_hi, s_hi, s_lo, labels, args.cd_solver)
                run.budget.add("unet", (2 if args.cd_solver == "heun" else 1) * x0.shape[0])
                tgt = denoise(target_net, x_lo, s_lo, labels)
                run.budget.add("unet", x0.shape[0])

            optimizer.zero_grad(set_to_none=True)
            acc = max(1, args.grad_accum)
            mb = max(1, x0.shape[0] // acc)
            for k in range(acc):
                sl = slice(k * mb, (k + 1) * mb)
                if sl.start >= x0.shape[0]:
                    break
                pred = denoise(student, x_hi[sl], s_hi, labels[sl])
                run.budget.add("unet", pred.shape[0], backward=True)
                loss = distance(pred, tgt[sl])
                (loss / acc).backward()
                losses.append(float(loss))
            torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                for pt, ps in zip(target_net.parameters(), student.parameters()):
                    pt.mul_(args.cd_ema).add_(ps.detach(), alpha=1 - args.cd_ema)

        run.log_epoch(epoch, student, optimizer, {"loss": losses})

    run.finish()


# ================================================================================================
# Method 3 -- CTM (Kim et al., 2024).  PARTIAL -- read this before quoting the number.
# ================================================================================================


class CTMStudent(torch.nn.Module):
    """EDM denoiser extended with a target-time input, i.e. g_theta(x, t, s).

    CTM's student is not a denoiser. It predicts where the PF-ODE started at t lands at an
    arbitrary earlier time s, so it needs a second time input that the EDM network does not have.
    We add one by injecting a learned embedding of log(s) into the network's noise-conditioning
    pathway: a hook on the inner UNet's `map_layer1` adds a vector computed from s. Setting
    s = sigma_min recovers the plain denoiser, and the embedding is initialised to zero, so at
    step 0 this module is exactly the teacher.

    THIS BREAKS TWO INVARIANTS of this file and both must be stated in the paper:
      1. the student is no longer parameter-identical to the other arms (it has an extra, small
         embedding module), so the trainable-parameter column is not exactly matched;
      2. it is not sampled by the shared M-step EDM sampler but by CTM's own deterministic jump
         sampler (`ctm_sample` below), which the checkpoint records as sampler="ctm".
    Anything comparing this row to the others is comparing an approximation of CTM. If you need
    CTM's published number, train it with the official repository on the pool written by
    --dump_pool and evaluate it with the same eval script.
    """

    def __init__(self, net, emb_dim=0):
        super().__init__()
        self.net = net
        inner = getattr(net, "model", None)
        target = None
        for name in ("map_layer1", "map_layer0", "map_noise"):
            if inner is not None and hasattr(inner, name):
                target = getattr(inner, name)
                self.hook_name = name
                break
        if target is None:
            raise RuntimeError(
                "CTM needs to inject a target-time embedding into the UNet's noise-conditioning "
                "pathway, and this checkpoint exposes no map_noise/map_layer0/map_layer1 module. "
                "Train CTM with the official repository on the pool from --dump_pool instead."
            )
        with torch.no_grad():
            probe = torch.zeros(1, 1)
            try:
                width = target.out_features
            except AttributeError:
                width = None
        if width is None:
            raise RuntimeError("Could not infer the conditioning width for the CTM s-embedding.")
        dim = emb_dim or width
        self.s_mlp = torch.nn.Sequential(
            torch.nn.Linear(1, dim), torch.nn.SiLU(), torch.nn.Linear(dim, width))
        torch.nn.init.zeros_(self.s_mlp[-1].weight)
        torch.nn.init.zeros_(self.s_mlp[-1].bias)
        self._s_vec = None
        target.register_forward_hook(self._add_s)
        print(f"[ctm] target-time embedding injected at model.{self.hook_name} (width {width})")

    def _add_s(self, module, inp, out):
        if self._s_vec is None:
            return out
        v = self._s_vec
        while v.dim() < out.dim():
            v = v.unsqueeze(-1)
        return out + v

    @property
    def img_channels(self):
        return self.net.img_channels

    @property
    def img_resolution(self):
        return self.net.img_resolution

    @property
    def label_dim(self):
        return self.net.label_dim

    def forward(self, x, sigma_t, sigma_s, labels):
        """g_theta(x, t, s): where the trajectory through (x, t) is at time s."""
        s = T._as_batch(sigma_s, x).reshape(-1, 1)
        self._s_vec = self.s_mlp(torch.log(s.clamp_min(1e-8)))
        try:
            out = self.net(x, T._as_batch(sigma_t, x), labels)
        finally:
            self._s_vec = None
        return out


@torch.no_grad()
def ctm_sample(model, latents, labels, sigmas):
    """CTM's deterministic jump sampler: x <- g(x, sigma_i, sigma_{i+1}) along the grid."""
    x = latents * sigmas[0]
    for i in range(len(sigmas) - 1):
        x = model(x, float(sigmas[i]), float(sigmas[i + 1]), labels)
    return x


def run_ctm(args, num_steps, base_net, pool, teacher_images, reward_fn, device):
    """Soft consistency matching + auxiliary DSM. The GAN term is off by default.

    Training signal, following CTM Sec. 4: sample t > u >= s on the discretised grid. Run the
    teacher solver from t to u to get x_u. The target is the EMA network's estimate of where that
    trajectory lands at s, and the prediction is the student's direct jump from t to s. Both are
    then pushed to sigma_min through the EMA network so the distance is measured on clean images,
    which is what makes an image-space metric like LPIPS meaningful.

    The auxiliary DSM term keeps the s = t diagonal an honest denoiser, without which the jump
    predictor drifts and the sampler degrades. CTM's third objective is a GAN term; it is exposed
    as --ctm_gan_weight but defaults to 0, because balancing three objectives with their own
    schedules is exactly where an unofficial reimplementation goes silently wrong. A run with
    --ctm_gan_weight 0 should be described as "CTM without the adversarial term", not as CTM.
    """
    run = BaselineRun(args, num_steps, pool, teacher_images, reward_fn, device)

    teacher = copy.deepcopy(base_net).to(device).eval().requires_grad_(False)
    inner, trainable = build_student(base_net, args, device, args.lora_rank, args.lora_alpha,
                                     args.lora_targets, "ctm-student")
    student = CTMStudent(inner, args.ctm_s_emb_dim).to(device)
    trainable = list(trainable) + list(student.s_mlp.parameters())
    target_net = copy.deepcopy(student).to(device).eval().requires_grad_(False)

    run.calibrate(student)
    run.extra_meta = {"sampler": "ctm", "ctm_s_emb": True}
    run.sample_for_eval = lambda st, lat, lbl: ctm_sample(st, lat, lbl, run.sigmas)
    optimizer = make_optimizer(args, trainable)

    grid = T.karras_sigmas(args.ctm_num_sigmas + 1, args.sigma_min, args.sigma_max, args.rho,
                           device, end_at_sigma_min=True)
    distance = metric_fn(args.ctm_metric, device)
    s_min = float(grid[-1])

    disc, disc_params, tap = None, [], None
    if args.ctm_gan_weight > 0:
        print("[ctm] WARNING: the adversarial term is enabled. Without CTM's own schedule for it "
              "this arm is not a faithful reproduction -- say so in the paper.")
        tap = FeatureTap(inner, args.disc_layer_regex)
        with torch.no_grad():
            probe = torch.zeros(1, inner.img_channels, inner.img_resolution, inner.img_resolution,
                                device=device)
            lbl = T.one_hot_labels(torch.zeros(1, dtype=torch.long), inner.label_dim, device)
            denoise(inner, probe, 1.0, lbl)
        disc = DiscHead(tap.feat.shape[1]).to(device)
        disc_params = list(disc.parameters())
        opt_d = make_optimizer(args, disc_params, lr=args.aux_lr)

    for epoch in range(args.num_epochs):
        if run.over_budget():
            break
        run.epoch_start()
        student.train()
        losses, dsm_losses, gan_losses = [], [], []
        for _ in range(args.num_batches_per_epoch):
            idx, _, cls, labels = run.sample_batch(student.label_dim)
            x0 = (T.to_unit(teacher_images[idx]).to(device) * 2 - 1)

            # t > u >= s on the grid.
            N = len(grid) - 1
            t_i = torch.randint(1, N, (1,)).item()
            if args.ctm_max_jump > 0:
                lo = max(0, t_i - args.ctm_max_jump)
            else:
                lo = 0
            s_i = torch.randint(lo, t_i, (1,)).item()
            u_i = torch.randint(s_i, t_i, (1,)).item()
            sig_t, sig_u, sig_s = float(grid[t_i]), float(grid[u_i]), float(grid[s_i])

            x_t = x0 + sig_t * torch.randn_like(x0)

            with torch.no_grad():
                # Teacher solves t -> u exactly (one Heun step per grid interval).
                x_u = x_t
                for j in range(t_i, u_i, -1):
                    x_u = teacher_ode_step(teacher, x_u, float(grid[j]), float(grid[j - 1]),
                                           labels, "heun")
                run.budget.add("unet", 2 * (t_i - u_i) * x0.shape[0])
                # Target: EMA jump u -> s, then s -> sigma_min for the image-space metric.
                tgt = target_net(x_u, sig_u, sig_s, labels)
                tgt = target_net(tgt, sig_s, s_min, labels) if s_i > 0 else tgt
                run.budget.add("unet", (2 if s_i > 0 else 1) * x0.shape[0])

            optimizer.zero_grad(set_to_none=True)
            acc = max(1, args.grad_accum)
            mb = max(1, x0.shape[0] // acc)
            for k in range(acc):
                sl = slice(k * mb, (k + 1) * mb)
                if sl.start >= x0.shape[0]:
                    break
                pred = student(x_t[sl], sig_t, sig_s, labels[sl])
                run.budget.add("unet", pred.shape[0], backward=True)
                if s_i > 0:
                    with torch.no_grad():
                        pass
                    pred_img = target_net(pred, sig_s, s_min, labels[sl])
                    run.budget.add("unet", pred.shape[0], backward=True)
                else:
                    pred_img = pred
                loss = distance(pred_img, tgt[sl])

                if args.ctm_dsm_weight > 0:
                    # s = t diagonal: the model must remain a denoiser.
                    dsm = F.mse_loss(student(x_t[sl], sig_t, sig_t, labels[sl]), x0[sl])
                    run.budget.add("unet", pred.shape[0], backward=True)
                    loss = loss + args.ctm_dsm_weight * dsm
                    dsm_losses.append(float(dsm))

                if args.ctm_gan_weight > 0:
                    denoise(inner, pred_img.detach() + s_min * torch.randn_like(pred_img),
                            s_min, labels[sl])
                    run.budget.add("unet", pred.shape[0], backward=True)
                    loss = loss - args.ctm_gan_weight * disc(tap.feat).mean()

                (loss / acc).backward()
                losses.append(float(loss))
            torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            optimizer.step()

            if args.ctm_gan_weight > 0:
                opt_d.zero_grad(set_to_none=True)
                with torch.no_grad():
                    fake_img = student(x_t, sig_t, sig_s, labels).detach()
                denoise(inner, fake_img + s_min * torch.randn_like(fake_img), s_min, labels)
                logit_fake = disc(tap.feat)
                denoise(inner, x0 + s_min * torch.randn_like(x0), s_min, labels)
                logit_real = disc(tap.feat)
                loss_d = F.relu(1 - logit_real).mean() + F.relu(1 + logit_fake).mean()
                loss_d.backward()
                opt_d.step()
                gan_losses.append(float(loss_d))

            with torch.no_grad():
                for pt, ps in zip(target_net.parameters(), student.parameters()):
                    pt.mul_(args.cd_ema).add_(ps.detach(), alpha=1 - args.cd_ema)

        stats = {"loss": losses}
        if dsm_losses:
            stats["loss_dsm"] = dsm_losses
        if gan_losses:
            stats["loss_gan"] = gan_losses
        run.log_epoch(epoch, student, optimizer, stats)

    run.finish()


# ================================================================================================
# Method 4/5 -- DMD and DMD2 (Yin et al., 2024)
# ================================================================================================


def run_dmd(args, num_steps, base_net, pool, teacher_images, reward_fn, device):
    """Distribution matching distillation.

    With scores expressed through the EDM denoiser, s(x,sigma) = (D(x,sigma) - x) / sigma^2, the
    approximate reverse-KL gradient reduces to a difference of denoiser outputs, so the generator
    loss is the standard "pretend the gradient is the residual" surrogate
    0.5 * ||x0 - stopgrad(x0 - g)||^2, whose gradient w.r.t. the generator is exactly g.

    dmd  : fake-score updates 1:1, plus the paired LPIPS regression against the cached teacher
           image for the SAME z_T.
    dmd2 : regression weight forced to 0, five fake-score updates per generator update, and a GAN
           head on the fake-score bottleneck. Multi-step students use backward simulation.
    """
    is_v2 = (args.method == "dmd2")
    reg_w = 0.0 if is_v2 else args.dmd_reg_weight
    gan_w = args.dmd_gan_weight if is_v2 else 0.0
    n_fake = args.dmd_fake_updates if is_v2 else 1

    run = BaselineRun(args, num_steps, pool, teacher_images, reward_fn, device)

    real_net = copy.deepcopy(base_net).to(device).eval().requires_grad_(False)
    gen, gen_params = build_student(base_net, args, device, args.lora_rank, args.lora_alpha,
                                    args.lora_targets, "dmd-generator")
    fake, fake_params = build_student(base_net, args, device, args.aux_lora_rank, args.lora_alpha,
                                      args.lora_targets, "dmd-fake-score")

    disc, disc_params, tap = None, [], None
    if gan_w > 0:
        tap = FeatureTap(fake, args.disc_layer_regex)
        with torch.no_grad():
            probe = torch.zeros(1, gen.img_channels, gen.img_resolution, gen.img_resolution,
                                device=device)
            lbl = T.one_hot_labels(torch.zeros(1, dtype=torch.long), gen.label_dim, device)
            denoise(fake, probe, 1.0, lbl)
        disc = DiscHead(tap.feat.shape[1]).to(device)
        disc_params = list(disc.parameters())

    run.calibrate(gen, extra_nets=[("fake_unet", fake)])
    opt_g = make_optimizer(args, gen_params)
    opt_d = make_optimizer(args, fake_params + disc_params,
                           lr=args.aux_lr * (args.disc_lr_mult if gan_w > 0 else 1.0))

    lpips_fn = None
    if reg_w > 0:
        import lpips as lpips_lib
        lpips_fn = lpips_lib.LPIPS(net="vgg").to(device).eval().requires_grad_(False)

    def rand_sigma(b):
        lo, hi = math.log(args.dmd_sigma_lo), math.log(args.dmd_sigma_hi)
        return torch.exp(torch.rand(b, device=device) * (hi - lo) + lo)

    for epoch in range(args.num_epochs):
        if run.over_budget():
            break
        run.epoch_start()
        gen.train()
        g_losses, d_losses, gan_losses = [], [], []

        for _ in range(args.num_batches_per_epoch):
            # ---------------------------------------------------------------- fake score updates
            for _ in range(n_fake):
                idx, lat, cls, labels = run.sample_batch(gen.label_dim)
                with torch.no_grad():
                    x0 = generator_sample(gen, lat, labels, run.sigmas, grad_step=None).detach()
                    run.budget.add("unet", lat.shape[0] * num_steps, is_nfe=True)

                sig = rand_sigma(x0.shape[0])
                x_t = x0 + sig.view(-1, 1, 1, 1) * torch.randn_like(x0)

                opt_d.zero_grad(set_to_none=True)
                pred = denoise(fake, x_t, sig, labels)
                run.budget.add("fake_unet", x0.shape[0], backward=True)
                loss_d = F.mse_loss(pred, x0)  # DSM on the generator's own distribution

                if gan_w > 0:
                    logit_fake = disc(tap.feat)
                    real_imgs = (T.to_unit(teacher_images[idx]).to(device) * 2 - 1)
                    sig_r = rand_sigma(real_imgs.shape[0])
                    x_r = real_imgs + sig_r.view(-1, 1, 1, 1) * torch.randn_like(real_imgs)
                    denoise(fake, x_r, sig_r, labels)
                    run.budget.add("fake_unet", real_imgs.shape[0], backward=True)
                    logit_real = disc(tap.feat)
                    loss_gan_d = F.relu(1 - logit_real).mean() + F.relu(1 + logit_fake).mean()
                    loss_d = loss_d + gan_w * loss_gan_d
                    gan_losses.append(float(loss_gan_d.detach()))

                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(fake_params + disc_params, args.max_grad_norm)
                opt_d.step()
                d_losses.append(float(loss_d.detach()))

            # ------------------------------------------------------------------ generator update
            idx, lat, cls, labels = run.sample_batch(gen.label_dim)
            grad_step = torch.randint(0, num_steps, (1,)).item() if num_steps > 1 else 0

            opt_g.zero_grad(set_to_none=True)
            x0, nfe = generator_sample(gen, lat, labels, run.sigmas, grad_step=grad_step,
                                       return_nfe=True)
            # Backward simulation stops at `grad_step`, so charge the forwards actually run:
            # (nfe - 1) under no_grad plus the single step that carries the backward.
            run.budget.add("unet", lat.shape[0] * (nfe - 1), is_nfe=True)
            run.budget.add("unet", lat.shape[0], backward=True, is_nfe=True)

            sig = rand_sigma(x0.shape[0])
            x_t = x0 + sig.view(-1, 1, 1, 1) * torch.randn_like(x0)

            with torch.no_grad():
                d_real = denoise(real_net, x_t, sig, labels)
                run.budget.add("unet", x0.shape[0])
                if args.dmd_guidance != 1.0:
                    d_uncond = denoise(real_net, x_t, sig, torch.zeros_like(labels))
                    d_real = d_uncond + args.dmd_guidance * (d_real - d_uncond)
                    run.budget.add("unet", x0.shape[0])
                d_fake = denoise(fake, x_t, sig, labels)
                run.budget.add("fake_unet", x0.shape[0])
                g = (d_fake - d_real)
                g = g / (d_real - x0).abs().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
                g = torch.nan_to_num(g)

            loss_g = 0.5 * F.mse_loss(x0, (x0 - g).detach(), reduction="mean")

            if reg_w > 0:
                tgt = (T.to_unit(teacher_images[idx]).to(device) * 2 - 1)
                loss_g = loss_g + reg_w * lpips_fn(x0.clamp(-1, 1), tgt).mean()

            if gan_w > 0:
                sig_g = rand_sigma(x0.shape[0])
                with FreezeParams(fake_params):
                    denoise(fake, x0 + sig_g.view(-1, 1, 1, 1) * torch.randn_like(x0), sig_g,
                            labels)
                    run.budget.add("fake_unet", x0.shape[0], backward=True)
                    loss_g = loss_g - gan_w * disc(tap.feat).mean()

            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(gen_params, args.max_grad_norm)
            opt_g.step()
            # The -gan term backpropagates into the discriminator head as well; drop those grads
            # so they cannot leak into the next opt_d.step().
            if gan_w > 0:
                opt_d.zero_grad(set_to_none=True)
            g_losses.append(float(loss_g.detach()))

        stats = {"loss": g_losses, "loss_fake": d_losses}
        if gan_losses:
            stats["loss_gan"] = gan_losses
        run.log_epoch(epoch, gen, opt_g, stats)

    run.finish()


# ================================================================================================
# Method 6/7 -- SiD and SiDA (Zhou et al., 2024)
# ================================================================================================


def run_sid(args, num_steps, base_net, pool, teacher_images, reward_fn, device):
    """Score identity Distillation.

    Generator objective -- SiD Eq. (23):

        L~_theta = (1 - alpha) * w(t)/sigma^4 * || f_phi - f_psi ||^2
                 +             w(t)/sigma^4 * ( f_phi - f_psi )^T ( f_psi - x_g )

    SiDA states the algebraically equivalent form -alpha||f_phi - f_psi||^2 +
    (f_phi - f_psi)^T (f_phi - x_g). Both are implemented and cross-checked at startup; if they
    ever disagree the transcription is wrong and the run aborts rather than silently producing a
    wrong baseline.

    Unlike DMD the gradient flows through BOTH networks: SiD backpropagates through d f_phi / d x_t
    and d f_psi / d x_t, not just the residual. We keep those graphs but freeze the parameters with
    `FreezeParams`, so the generator step pays for the activations but not for a second set of
    parameter gradients.

    Honest note on the budget: SiD's published ImageNet-64 result uses an effective batch of ~8192
    and on the order of 5e8 generated images. Nothing here recovers that on one device. The number
    this run produces is a statement about the low-budget regime and must be written up that way.
    """
    is_adv = (args.method == "sida")
    gan_w = args.sid_gan_weight if is_adv else 0.0
    run = BaselineRun(args, num_steps, pool, teacher_images, reward_fn, device)

    real_net = copy.deepcopy(base_net).to(device).eval().requires_grad_(False)
    gen, gen_params = build_student(base_net, args, device, args.lora_rank, args.lora_alpha,
                                    args.lora_targets, "sid-generator")
    fake, fake_params = build_student(base_net, args, device, args.aux_lora_rank, args.lora_alpha,
                                      args.lora_targets, "sid-fake-score")

    disc, disc_params, tap = None, [], None
    if gan_w > 0:
        tap = FeatureTap(fake, args.disc_layer_regex)
        with torch.no_grad():
            probe = torch.zeros(1, gen.img_channels, gen.img_resolution, gen.img_resolution,
                                device=device)
            lbl = T.one_hot_labels(torch.zeros(1, dtype=torch.long), gen.label_dim, device)
            denoise(fake, probe, 1.0, lbl)
        disc = DiscHead(tap.feat.shape[1]).to(device)
        disc_params = list(disc.parameters())

    run.calibrate(gen, extra_nets=[("fake_unet", fake)])
    opt_g = make_optimizer(args, gen_params)
    opt_d = make_optimizer(args, fake_params + disc_params, lr=args.aux_lr)

    alpha = args.sid_alpha

    def sid_terms(f_phi, f_psi, x_g):
        d = f_phi - f_psi
        eq23 = ((1 - alpha) * (d ** 2).flatten(1).sum(-1)
                + (d * (f_psi - x_g)).flatten(1).sum(-1))
        sida = (-alpha * (d ** 2).flatten(1).sum(-1)
                + (d * (f_phi - x_g)).flatten(1).sum(-1))
        return eq23, sida

    with torch.no_grad():
        a_, b_, c_ = (torch.randn(4, 3, 8, 8, device=device) for _ in range(3))
        e_, s_ = sid_terms(a_, b_, c_)
        if not torch.allclose(e_, s_, atol=1e-4, rtol=1e-4):
            raise RuntimeError("SiD loss transcription self-check failed -- do not trust this run.")
        print("[sid] Eq.(23) and the SiDA form agree; alpha =", alpha)

    def rand_sigma(b):
        lo, hi = math.log(args.sid_sigma_lo), math.log(args.sid_sigma_hi)
        return torch.exp(torch.rand(b, device=device) * (hi - lo) + lo)

    for epoch in range(args.num_epochs):
        if run.over_budget():
            break
        run.epoch_start()
        gen.train()
        g_losses, d_losses, gan_losses = [], [], []

        for _ in range(args.num_batches_per_epoch):
            # ------------------------------------------------------- psi (fake score) update(s)
            for _ in range(args.sid_fake_updates):
                idx, lat, cls, labels = run.sample_batch(gen.label_dim)
                with torch.no_grad():
                    x_g = generator_sample(gen, lat, labels, run.sigmas, grad_step=None).detach()
                    run.budget.add("unet", lat.shape[0] * num_steps, is_nfe=True)

                sig = rand_sigma(x_g.shape[0])
                x_t = x_g + sig.view(-1, 1, 1, 1) * torch.randn_like(x_g)

                opt_d.zero_grad(set_to_none=True)
                pred = denoise(fake, x_t, sig, labels)
                run.budget.add("fake_unet", x_g.shape[0], backward=True)
                loss_d = F.mse_loss(pred, x_g)

                if gan_w > 0:
                    logit_fake = disc(tap.feat)
                    real_imgs = (T.to_unit(teacher_images[idx]).to(device) * 2 - 1)
                    sig_r = rand_sigma(real_imgs.shape[0])
                    denoise(fake, real_imgs + sig_r.view(-1, 1, 1, 1) * torch.randn_like(real_imgs),
                            sig_r, labels)
                    run.budget.add("fake_unet", real_imgs.shape[0], backward=True)
                    logit_real = disc(tap.feat)
                    loss_gan_d = F.relu(1 - logit_real).mean() + F.relu(1 + logit_fake).mean()
                    loss_d = loss_d + gan_w * loss_gan_d
                    gan_losses.append(float(loss_gan_d.detach()))

                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(fake_params + disc_params, args.max_grad_norm)
                opt_d.step()
                d_losses.append(float(loss_d.detach()))

            # ------------------------------------------------------------------ theta (generator)
            idx, lat, cls, labels = run.sample_batch(gen.label_dim)
            grad_step = torch.randint(0, num_steps, (1,)).item() if num_steps > 1 else 0

            opt_g.zero_grad(set_to_none=True)
            x_g, nfe = generator_sample(gen, lat, labels, run.sigmas, grad_step=grad_step,
                                        return_nfe=True)
            run.budget.add("unet", lat.shape[0] * max(nfe - 1, 0), is_nfe=True)
            run.budget.add("unet", lat.shape[0], backward=True, is_nfe=True)

            sig = rand_sigma(x_g.shape[0])
            x_t = x_g + sig.view(-1, 1, 1, 1) * torch.randn_like(x_g)

            # Graphs are needed through both networks, parameters are not.
            with FreezeParams(fake_params):
                f_phi = denoise(real_net, x_t, sig, labels)
                f_psi = denoise(fake, x_t, sig, labels)
                run.budget.add("unet", x_g.shape[0], backward=True)
                run.budget.add("fake_unet", x_g.shape[0], backward=True)

                eq23, _ = sid_terms(f_phi, f_psi, x_g)
                if args.sid_weight == "sigma4":
                    w = 1.0 / (sig ** 4)
                else:
                    # Scale-free per-sample normaliser: update magnitude independent of sigma
                    # without needing the paper's omega(t).
                    w = 1.0 / (f_phi.detach() - x_g.detach()).abs().mean(
                        dim=(1, 2, 3)).clamp_min(1e-5)
                    w = w / x_g[0].numel()
                loss_g = (w * eq23).mean()

                if gan_w > 0:
                    sig_g = rand_sigma(x_g.shape[0])
                    denoise(fake, x_g + sig_g.view(-1, 1, 1, 1) * torch.randn_like(x_g), sig_g,
                            labels)
                    run.budget.add("fake_unet", x_g.shape[0], backward=True)
                    loss_g = loss_g - gan_w * disc(tap.feat).mean()

            loss_g = torch.nan_to_num(loss_g)
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(gen_params, args.max_grad_norm)
            opt_g.step()
            if gan_w > 0:
                opt_d.zero_grad(set_to_none=True)
            g_losses.append(float(loss_g.detach()))

        stats = {"loss": g_losses, "loss_fake": d_losses}
        if gan_losses:
            stats["loss_gan"] = gan_losses
        run.log_epoch(epoch, gen, opt_g, stats)

    run.finish()


# ================================================================================================
# Method 8 -- DRaFT: direct reward backpropagation (the control for the RL claim)
# ================================================================================================


def run_draft(args, num_steps, base_net, pool, teacher_images, reward_fn, device):
    """Maximise the ReDiF reward by differentiating through the sampler instead of by PPO.

    This is the most important baseline in the paper: the only one that holds the reward fixed and
    varies ONLY the optimiser. Pool, schedule, step count, LoRA configuration, batch size and
    budget are identical to the ReDiF run.

    Two caveats to report alongside the number:
      * the reward must be differentiable, so only the differentiable subset of --reward_fn is
        usable. A non-differentiable term is exactly what this baseline cannot do, which is the
        point;
      * memory grows with --draft_k. Report K and the peak VRAM; a comparison that quietly gives
        this arm gradient checkpointing and the RL arm none is not a fair one.
    """
    run = BaselineRun(args, num_steps, pool, teacher_images, reward_fn, device)
    student, trainable = build_student(base_net, args, device, args.lora_rank, args.lora_alpha,
                                       args.lora_targets, "draft-student")
    run.calibrate(student)
    optimizer = make_optimizer(args, trainable)

    diffable = {"clip", "dino", "perception", "lpips", "mse"}
    bad = [t for t in reward_fn.terms if t not in diffable]
    if bad:
        raise ValueError(
            f"Reward term(s) {bad} are not differentiable and cannot be optimised by direct "
            "backpropagation. That is the structural difference this baseline exists to expose -- "
            "run it with a differentiable subset and say so in the paper."
        )

    def differentiable_reward(imgs_pm1, target_u8):
        """Same embedding spaces as RewardBank, but WITH gradients through the student image."""
        s01 = (imgs_pm1.clamp(-1, 1) + 1) / 2
        t01 = T.to_unit(target_u8).to(device)
        total = 0.0
        for term in reward_fn.terms:
            w = reward_fn.weights[term]
            if term == "clip":
                v = reward_fn._cosine(reward_fn._embed_clip(s01), reward_fn._embed_clip(t01))
            elif term == "dino":
                v = reward_fn._cosine(reward_fn._embed_dino(s01), reward_fn._embed_dino(t01))
            elif term == "perception":
                v = reward_fn._cosine(reward_fn._embed_pe(s01), reward_fn._embed_pe(t01))
            elif term == "lpips":
                v = reward_fn._term_lpips(s01, t01)
            else:
                v = reward_fn._term_mse(s01, t01)
            total = total + w * v
        return total.mean()

    for epoch in range(args.num_epochs):
        if run.over_budget():
            break
        run.epoch_start()
        student.train()
        losses, rewards = [], []
        for _ in range(args.num_batches_per_epoch):
            idx, lat, cls, labels = run.sample_batch(student.label_dim)
            optimizer.zero_grad(set_to_none=True)

            k = max(1, min(args.draft_k, num_steps))
            x = lat * run.sigmas[0]
            with torch.no_grad():
                for i in range(num_steps - k):
                    s_f, s_t = float(run.sigmas[i]), float(run.sigmas[i + 1])
                    s_d, s_u = T.ancestral_coeffs(s_f, s_t, args.draft_eta)
                    mean, _ = T.edm_step_mean(student, x, s_f, s_d, labels)
                    x = mean.float() + (s_u * torch.randn_like(mean) if s_u > 0 else 0.0)
                run.budget.add("unet", lat.shape[0] * (num_steps - k), is_nfe=True)

            for i in range(num_steps - k, num_steps):
                s_f, s_t = float(run.sigmas[i]), float(run.sigmas[i + 1])
                s_d, s_u = T.ancestral_coeffs(s_f, s_t, args.draft_eta)
                mean, _ = T.edm_step_mean(student, x, s_f, s_d, labels)
                x = mean.float() + (s_u * torch.randn_like(mean) if s_u > 0 else 0.0)
            run.budget.add("unet", lat.shape[0] * k, backward=True, is_nfe=True)

            r = differentiable_reward(x, teacher_images[idx])
            run.budget.add("reward", 2 * lat.shape[0])
            loss = -r
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            optimizer.step()
            losses.append(float(loss))
            rewards.append(float(r))

        run.log_epoch(epoch, student, optimizer,
                      {"loss": losses, "train_reward": rewards, "draft_k": k})

    run.finish()


# ================================================================================================
# Main
# ================================================================================================


METHODS = {
    "progressive": run_progressive,
    "consistency": run_consistency,
    "ctm": run_ctm,
    "dmd": run_dmd,
    "dmd2": run_dmd,
    "sid": run_sid,
    "sida": run_sid,
    "draft": run_draft,
}


def main():
    args = parse_args()
    global T
    T = load_train_module(args.train_script)

    # Learning rates: per-method defaults unless overridden.
    if args.lr <= 0:
        table = DEFAULT_LORA_LR if args.lora_rank > 0 else DEFAULT_FULL_LR
        args.lr = table[args.method]
        print(f"[init] --lr not given; using the {args.method} default for a "
              f"{'LoRA' if args.lora_rank > 0 else 'full'} student: {args.lr:g}")
    if args.aux_lr <= 0:
        args.aux_lr = 3e-4 if args.aux_lora_rank > 0 else 1e-5

    if not args.run_name:
        args.run_name = build_run_name(args)

    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = args.device
    autocast_ctx = T.make_autocast(device, None)

    steps_list = [int(s) for s in str(args.student_steps).replace(" ", "").split(",") if s]
    print(f"[init] method={args.method}, student step counts {steps_list}, "
          f"logs -> {os.path.abspath(args.output_dir)}")

    print("[init] loading EDM teacher ...")
    teacher = T.load_edm(args.teacher_pkl, device, cache_dir=args.ckpt_dir,
                         edm_repo=args.edm_repo).eval().requires_grad_(False)
    teacher.use_fp16 = bool(args.teacher_fp16)
    assert teacher.label_dim > 0, "The ImageNet-64 EDM checkpoint must be class-conditional."

    blob = T.peek_teacher_cache(args.teacher_cache)
    if (blob is not None and args.reuse_cache_pool
            and blob.get("pool_seed") == args.pool_seed
            and blob.get("num_pairs") != args.num_pairs):
        print(f"[cache] adopting the cached pool size {blob['num_pairs']}")
        args.num_pairs = blob["num_pairs"]

    pool = T.PairPool(args.num_pairs, args.num_classes_used, teacher.label_dim,
                      teacher.img_channels, teacher.img_resolution, args.pool_seed)
    teacher_images = T.build_teacher_cache(args, teacher, pool, device, autocast_ctx, blob=blob)

    if args.dump_pool:
        torch.save({"latents": pool.latents, "classes": pool.classes, "images": teacher_images,
                    "pool_seed": args.pool_seed, "num_pairs": pool.n,
                    "teacher_steps": args.teacher_steps}, args.dump_pool)
        print(f"[done] wrote {os.path.abspath(args.dump_pool)} -- feed this to an external "
              f"baseline implementation so its result stays comparable.")
        return

    base_net = copy.deepcopy(teacher).cpu()
    base_net.use_fp16 = bool(args.student_fp16)
    del teacher
    torch.cuda.empty_cache()

    reward_fn = T.RewardBank(args, device)

    for num_steps in steps_list:
        METHODS[args.method](args, num_steps, base_net, pool, teacher_images, reward_fn, device)

    print("[done] all runs finished")


if __name__ == "__main__":
    main()