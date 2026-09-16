"""
Plug-in experiments for ReDiF: existing distillation methods with ReDiF's PPO procedure added.

Fills the "+RL" rows of the plug-in table. Imports BOTH `train_ppo_imagenet_edm.py` (as T) and
`train_baselines_imagenet_edm.py` (as B) and reuses their objects, so a "+RL" row and its baseline
row differ only in the optimization procedure.

Every PPO component comes from the ReDiF script rather than being reimplemented:
`T.ancestral_coeffs`, `T.edm_step_mean`, `T.gaussian_logprob`, `T.student_sample_det`,
`T.PerKeyStatTracker`, `T.group_advantages`. The argument names are the ReDiF ones (--eta,
--clip_range, --inner_epochs, --kl_coeff, --stat_key, --adv_clip_max, --group_size, ...), so the
values from your ReDiF launch command transfer verbatim.

Defaults below match that command:
    --student_steps 8 --eta 1 --lora_rank 4 --lr 3e-4 --inner_epochs 4 --clip_range 1e-3
    --kl_coeff 0.02 --sample_batch_size 32 --num_batches_per_epoch 1 --num_epochs 100
    --num_pairs 1000

Modes
-----
    pd+rl     Progressive Distillation's STRUCTURE (staged halving, each stage's student becoming
              the next stage's reference) with its supervised loss REPLACED by the PPO objective.
    cd+rl     Consistency Distillation's STRUCTURE (multistep consistency sampler: denoise to x0,
              renoise to the next sigma) with the consistency distance REPLACED by PPO. The EMA
              target is kept as the KL reference, the only role left for it.
    dmd2+rl   DMD2 unchanged -- fake-score net, two time-scale updates, GAN head, backward
              simulation -- with the PPO surrogate ADDED to the generator loss under --rl_weight.

Memory: where the backward pass happens
---------------------------------------
`ppo_loss` calls .backward() INSIDE the loop over transitions, once per (step, minibatch), and
accumulates gradients -- exactly what `train_ppo_imagenet_edm.py` does in its --ppo_style coco
branch (`step_loss.backward()` inside the timestep loop). Peak memory is therefore one UNet
forward, not one per student step.

An earlier version of this file summed the per-step surrogates into a single tensor and called
.backward() once at the end. That is mathematically the same gradient -- the rollout is produced
under no_grad, so the steps share no graph -- but it keeps the activations of ALL M forwards alive
simultaneously, which is ~M times the activation memory of the corresponding baseline and is what
made pd+rl OOM at 54 GB where `--method progressive` fitted in 28 GB. Do not "simplify" it back.

--train_batch_size additionally splits each step's batch into microbatches, so rollout batch size
and peak memory are decoupled. It does not change the gradient: the advantages were whitened
before the update, and every microbatch is weighted by its share of the batch.

Two more things to check before quoting these numbers
-----------------------------------------------------
1. The ReDiF script keeps the student in eval() during the PPO update, because the EDM ImageNet-64
   checkpoint has dropout=0.10 and recomputing log-probs with dropout on biases the importance
   ratio away from 1 on the first inner epoch. This file does the same. Do not "fix" it to
   .train().
2. With the ReDiF default --ppo_style coco, its KL term is the batch constant
   0.5*||x_student - x_teacher||^2, so --kl_coeff there scales a quantity with NO gradient. Here
   --kl_style per_step_ref (the default) makes the KL an actual regularizer on the policy mean.
   Use the same setting in both runs, and state in the paper which one the reported numbers use.
"""

import argparse
import copy
import importlib.util
import math
import os
import random
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))

T = None   # ReDiF training script
B = None   # baselines module


def load_module(path, name):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find {name} at {path}. Pass the path explicitly.")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ================================================================================================
# Args -- names and defaults follow train_ppo_imagenet_edm.py
# ================================================================================================


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--train_script", type=str,
                   default=os.path.join(HERE, "train_ppo_imagenet_edm.py"))
    p.add_argument("--baselines_script", type=str,
                   default=os.path.join(HERE, "train_baselines_imagenet_edm.py"))
    p.add_argument("--mode", type=str, required=True, choices=["pd+rl", "cd+rl", "dmd2+rl"])

    # --- models / schedule ------------------------------------------------------------------------
    p.add_argument("--teacher_pkl", type=str,
                   default="https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-imagenet-64x64-cond-adm.pkl")
    p.add_argument("--ckpt_dir", type=str, default="./checkpoints")
    p.add_argument("--edm_repo", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--teacher_fp16", type=int, default=1)
    p.add_argument("--student_fp16", type=int, default=0)

    p.add_argument("--student_steps", type=str, default="8")
    p.add_argument("--teacher_steps", type=int, default=256)
    p.add_argument("--sigma_min", type=float, default=0.002)
    p.add_argument("--sigma_max", type=float, default=80.0)
    p.add_argument("--rho", type=float, default=7.0)
    p.add_argument("--eta", type=float, default=1.0,
                   help="Sampler stochasticity. Must be > 0 for the ancestral policy to have a "
                        "density. cd+rl ignores it: its renoising step is already Gaussian.")

    # --- pool / cache ------------------------------------------------------------------------------
    p.add_argument("--num_pairs", type=int, default=1000)
    p.add_argument("--num_classes_used", type=int, default=1000)
    p.add_argument("--pool_seed", type=int, default=1234)
    p.add_argument("--active_pairs", type=int, default=0)
    p.add_argument("--teacher_cache", type=str, default="./teacher_cache_in64.pt")
    p.add_argument("--overwrite_cache", type=int, default=0)
    p.add_argument("--reuse_cache_pool", type=int, default=1)
    p.add_argument("--online_teacher", type=int, default=0)
    p.add_argument("--precompute_batch", type=int, default=128)

    # --- optimization ------------------------------------------------------------------------------
    p.add_argument("--num_epochs", type=int, default=100)
    p.add_argument("--sample_batch_size", type=int, default=32)
    p.add_argument("--num_batches_per_epoch", type=int, default=1)
    p.add_argument("--train_batch_size", type=int, default=32,
                   help="PPO microbatch. Each transition's batch is split into chunks of this "
                        "size, each backpropagated separately, so peak memory does not scale "
                        "with --sample_batch_size. 0 = no splitting.")
    p.add_argument("--grad_accum", type=int, default=1,
                   help="Kept for attribute compatibility with the baselines module. The PPO "
                        "update already accumulates over every (step, microbatch) before the "
                        "single optimizer step, so this is not used here.")
    p.add_argument("--inner_epochs", type=int, default=4)
    p.add_argument("--clip_range", type=float, default=1e-3)
    p.add_argument("--adv_clip_max", type=float, default=5.0)
    p.add_argument("--group_size", type=int, default=1,
                   help=">1 rolls each conditioning several times and uses a within-group "
                        "baseline, exactly as in the ReDiF script.")
    p.add_argument("--stat_key", type=str, default="pair", choices=["pair", "class", "batch"])
    p.add_argument("--stat_buffer", type=int, default=16)
    p.add_argument("--stat_min_count", type=int, default=16)
    p.add_argument("--adv_normalize", type=str, default="global_std")
    p.add_argument("--kl_coeff", type=float, default=0.02)
    p.add_argument("--kl_style", type=str, default="per_step_ref",
                   choices=["per_step_ref", "coco_latent"],
                   help="per_step_ref: KL between the policy mean and the reference mean at every "
                        "visited state, which HAS a gradient. coco_latent: the batch constant the "
                        "ReDiF script adds by default, which does NOT.")
    p.add_argument("--kl_mode", type=str, default="mse", choices=["mse", "analytic"])
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--aux_lr", type=float, default=0.0,
                   help="Fake-score / discriminator rate for dmd2+rl. 0 = 3e-4 with a LoRA aux "
                        "net, 1e-5 with a fully trained one.")
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--adam_beta1", type=float, default=0.9)
    p.add_argument("--adam_beta2", type=float, default=0.999)
    p.add_argument("--adam_eps", type=float, default=1e-8)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--allow_tf32", type=int, default=1)
    p.add_argument("--seed", type=int, default=24)

    p.add_argument("--lora_rank", type=int, default=4)
    p.add_argument("--lora_alpha", type=float, default=0)
    p.add_argument("--lora_targets", type=str, default="qkv|proj|affine")
    p.add_argument("--aux_lora_rank", type=int, default=0)

    p.add_argument("--traj_on_cpu", type=int, default=0,
                   help="Keep the rollout buffer (states, actions, reference means) in pinned CPU "
                        "memory and move it to the GPU one microbatch at a time, as the ReDiF "
                        "script does. Saves roughly 3 * M * B * C * H * W floats of VRAM at the "
                        "cost of a host-device copy per microbatch. Usually unnecessary once the "
                        "per-step backward is in place; turn it on if you are still tight.")

    p.add_argument("--flop_budget_pflops", type=float, default=0.0)
    p.add_argument("--wall_budget_min", type=float, default=0.0)
    p.add_argument("--count_flops", type=int, default=1)

    p.add_argument("--rl_weight", type=float, default=1.0,
                   help="Weight of the PPO surrogate when ADDED to a baseline loss (dmd2+rl). "
                        "Ignored by the modes that replace the loss. Report it: it is a "
                        "hyperparameter that does not exist in either parent method.")

    # --- structural knobs of the augmented baselines -------------------------------------------------
    p.add_argument("--pd_start_steps", type=int, default=64)
    p.add_argument("--cd_ema", type=float, default=0.95)
    p.add_argument("--dmd_fake_updates", type=int, default=5)
    p.add_argument("--dmd_gan_weight", type=float, default=1e-3)
    p.add_argument("--dmd_guidance", type=float, default=1.0)
    p.add_argument("--dmd_sigma_lo", type=float, default=0.02)
    p.add_argument("--dmd_sigma_hi", type=float, default=80.0)
    p.add_argument("--disc_layer_regex", type=str, default=r"model\.enc\.")
    p.add_argument("--disc_lr_mult", type=float, default=1.0)

    # --- reward --------------------------------------------------------------------------------------
    p.add_argument("--reward_fn", type=str, default="clip+dino")
    p.add_argument("--reward_weights", type=str, default=None)
    p.add_argument("--clip_model", type=str, default="openai/clip-vit-base-patch32")
    p.add_argument("--dino_model", type=str, default="vit_base_patch16_dinov3.lvd1689m")
    p.add_argument("--dino_tokens", type=str, default="patch", choices=["patch", "cls"])
    p.add_argument("--perception_model", type=str, default="vit_pe_core_base_patch16_224.fb")
    p.add_argument("--reward_resolution", type=int, default=224)
    p.add_argument("--lpips_resolution", type=int, default=64)
    p.add_argument("--kl_bins", type=int, default=32)

    # --- logging / io --------------------------------------------------------------------------------
    p.add_argument("--output_dir", type=str, default="./edm_plugin_logs")
    p.add_argument("--run_name", type=str, default="")
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--num_checkpoint_limit", type=int, default=5)
    p.add_argument("--resume_from", type=str, default="")
    p.add_argument("--sample_every", type=int, default=1)
    p.add_argument("--eval_reward_n", type=int, default=64)
    p.add_argument("--eval_eta", type=float, default=0.0)
    p.add_argument("--eval_seed", type=int, default=12345)
    p.add_argument("--unique_run_dir", type=int, default=1)
    p.add_argument("--plot_band", type=str, default="std", choices=["sem", "std", "none"])
    p.add_argument("--use_wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="redif-edm-plugin")

    # Present so BaselineRun sees the same attribute surface as in the baselines module.
    p.add_argument("--method", type=str, default="")
    p.add_argument("--draft_k", type=int, default=1)
    p.add_argument("--draft_eta", type=float, default=0.0)

    args = p.parse_args()
    args.method = args.mode.replace("+", "_")
    return args


def build_run_name(args, num_steps=None):
    parts = [args.mode.replace("+", "-"),
             f"M{num_steps}" if num_steps is not None else None,
             f"lr{args.lr:g}",
             f"lora{args.lora_rank}" if args.lora_rank > 0 else "full",
             f"bs{args.sample_batch_size}x{args.num_batches_per_epoch}",
             f"eta{args.eta:g}", f"eps{args.clip_range:g}", f"ie{args.inner_epochs}",
             f"kl{args.kl_coeff:g}-{args.kl_style}",
             f"rlw{args.rl_weight:g}" if args.mode == "dmd2+rl" else None,
             f"seed{args.seed}"]
    return "_".join(str(x) for x in parts if x)


# ================================================================================================
# PPO over a low-step sampler, built on the ReDiF primitives
# ================================================================================================


class SamplerPolicy:
    """Wraps a low-step sampler as a stochastic policy: step i maps x -> (mean, sigma_up).

    `ancestral` is the ReDiF policy: the EDM Euler step to sigma_down plus injected noise sigma_up,
    which is what gives the transition a density.

    `consistency` is the multistep consistency sampler kept by cd+rl: denoise to x0, renoise to the
    next sigma. That renoising is already Gaussian with std sigma_{i+1}, so no eta is needed.
    """

    def __init__(self, kind, sigmas, eta):
        self.kind, self.sigmas, self.eta = kind, sigmas, eta
        self.n = len(sigmas) - 1

    def step(self, net, x, i, labels):
        """`i` indexes the SIGMA SCHEDULE, not the position in the recorded trajectory. The two
        differ whenever a transition was skipped during the rollout, which is why the rollout
        stores the schedule index alongside each recorded transition."""
        s_f, s_t = float(self.sigmas[i]), float(self.sigmas[i + 1])
        if self.kind == "consistency":
            return B.denoise(net, x, s_f, labels).float(), s_t
        s_d, s_u = T.ancestral_coeffs(s_f, s_t, self.eta)
        mean, _ = T.edm_step_mean(net, x, s_f, s_d, labels)
        return mean.float(), float(s_u)

    @torch.no_grad()
    def rollout(self, net, ref_net, latents, labels, on_cpu=False):
        """Mirror of T.student_rollout for whichever sampler this policy wraps.

        A transition with sigma_up == 0 is deterministic: it is executed but not recorded, because
        it has no density and therefore no policy gradient. `steps` keeps the schedule index of
        every recorded transition, so the PPO update recomputes each log-prob at the sigma that
        actually produced it even when some transitions were skipped.
        """
        def keep(t):
            return t.detach().to("cpu", non_blocking=True) if on_cpu else t.clone()

        x = latents * self.sigmas[0]
        cur, nxt, logps, refs, ups, steps = [], [], [], [], [], []
        for i in range(self.n):
            mean, s_up = self.step(net, x, i, labels)
            if s_up <= 0:
                x = mean
                continue
            ref_mean = self.step(ref_net, x, i, labels)[0] if ref_net is not None else mean
            x_next = mean + s_up * torch.randn_like(mean)
            cur.append(keep(x))
            nxt.append(keep(x_next))
            logps.append(keep(T.gaussian_logprob(x_next, mean, s_up)))
            refs.append(keep(ref_mean))
            ups.append(s_up)
            steps.append(i)
            x = x_next
        if not cur:
            raise RuntimeError("No stochastic transition was recorded: every sigma_up is 0. "
                               "Increase --eta.")
        return dict(cur=cur, next=nxt, logps=logps, refs=refs, ups=ups, steps=steps,
                    images=x, scored_steps=len(cur))


def make_advantages(args, keys, rewards, tracker):
    """Identical selection logic to the ReDiF script."""
    if args.group_size > 1:
        adv, within = T.group_advantages(keys, rewards, args.adv_normalize)
    elif tracker is not None and args.stat_key != "batch":
        adv, within = tracker.update(keys, rewards), 0.0
    else:
        adv, within = (rewards - rewards.mean()) / (rewards.std() + 1e-6), 0.0
    return np.clip(adv, -args.adv_clip_max, args.adv_clip_max), within


def ppo_loss(policy, net, traj, labels, adv, args, budget=None, weight=1.0, device=None):
    """Clipped surrogate over the scored transitions, plus the per-step reference KL.

    Backpropagates INSIDE the loop, once per (transition, microbatch), and accumulates the
    gradients -- the structure of `train_ppo_imagenet_edm.py`'s --ppo_style coco branch. Peak
    memory is one UNet forward at --train_batch_size, independent of the student's step count and
    of --sample_batch_size. See the memory note at the top of this file.

    The gradient is identical to summing every term into one tensor and calling .backward() once:
    the rollout ran under no_grad, so the transitions share no graph, and each microbatch is
    weighted by its share of the batch.

    Gradients are ACCUMULATED, so do not call optimizer.zero_grad() between transitions. `weight`
    scales the whole surrogate, for the modes that ADD it to a baseline loss.

    Returns (surrogate value as a float, stats). The student must be in eval() mode; see the
    dropout note at the top of this file.
    """
    n = traj["scored_steps"]
    bs = int(adv.shape[0])
    mb = int(getattr(args, "train_batch_size", 0) or bs)
    mb = max(1, min(mb, bs))
    use_kl = args.kl_coeff > 0 and args.kl_style == "per_step_ref"
    dev = device if device is not None else adv.device

    total, kl_total, clipped, ratios = 0.0, 0.0, 0.0, []
    for j in range(n):
        i_sigma = traj["steps"][j]
        s_up = traj["ups"][j]
        x_all, a_all, lp_all, ref_all = (traj["cur"][j], traj["next"][j],
                                         traj["logps"][j], traj["refs"][j])
        for start in range(0, bs, mb):
            sl = slice(start, min(start + mb, bs))
            frac = (sl.stop - sl.start) / bs          # this microbatch's share of the batch

            x = x_all[sl].to(dev, non_blocking=True)
            a = a_all[sl].to(dev, non_blocking=True)
            lp_old = lp_all[sl].to(dev, non_blocking=True)
            adv_mb = adv[sl]

            mean, _ = policy.step(net, x, i_sigma, labels[sl])
            if budget is not None:
                budget.add("unet", mean.shape[0], backward=True)

            lp = T.gaussian_logprob(a, mean, s_up)
            ratio = torch.exp(lp - lp_old)
            unclipped = -adv_mb * ratio
            clamped = -adv_mb * torch.clamp(ratio, 1.0 - args.clip_range, 1.0 + args.clip_range)
            term = torch.max(unclipped, clamped).mean()

            # .detach() before float(): these are log values only, and reading a scalar off a
            # live graph node keeps that node referenced until the next iteration overwrites it.
            total += float(term.detach()) * frac / n
            clipped += float((torch.abs(ratio.detach() - 1.0) > args.clip_range)
                             .float().mean()) * frac / n
            ratios.append(float(ratio.detach().mean()))

            if use_kl:
                ref = ref_all[sl].to(dev, non_blocking=True).to(mean.dtype)
                kl = ((mean - ref) ** 2).flatten(1).mean(-1)
                if args.kl_mode == "analytic":
                    kl = kl / (2 * s_up ** 2)
                kl_total += float(kl.detach().mean()) * frac / n
                term = term + args.kl_coeff * kl.mean()

            (weight * term * frac / n).backward()

    stats = {"ppo_surrogate": total, "clip_frac": clipped, "ratio": float(np.mean(ratios))}
    if use_kl:
        stats["kl"] = kl_total
    return total, stats


def sample_group_batch(args, run, pool, label_dim, device):
    """Group sampling as in the ReDiF script: n_groups distinct pairs, each rolled group_size
    times, so the within-group spread is caused only by exploration noise. Restricted to the
    training split, so the held-out eval_reward pairs stay unseen."""
    bs = args.sample_batch_size
    n_groups = max(1, bs // max(1, args.group_size))
    train_idx = run.train_idx
    n_active = len(train_idx) if args.active_pairs <= 0 else min(args.active_pairs, len(train_idx))
    sel = torch.randint(0, n_active, (n_groups,)).repeat_interleave(max(1, args.group_size))[:bs]
    idx = train_idx[sel]
    lat, cls = pool.batch(idx)
    labels = T.one_hot_labels(cls, label_dim, device)
    return idx, lat.to(device), cls, labels


def rollout_score_advantage(args, run, pool, policy, net, ref_net, reward_fn, tracker, device,
                            reference_u8=None, teacher_images=None):
    """Sample a batch, roll the policy out, score it and whiten the advantage."""
    idx, lat, cls, labels = sample_group_batch(args, run, pool,
                                               B.BaselineRun._label_dim(net), device)
    traj = policy.rollout(net, ref_net, lat, labels, on_cpu=bool(args.traj_on_cpu))
    run.budget.add("unet", lat.shape[0] * policy.n, is_nfe=True)
    if ref_net is not None:
        run.budget.add("unet", lat.shape[0] * traj["scored_steps"])
    target = reference_u8 if reference_u8 is not None else teacher_images[idx]
    rewards, _ = reward_fn(traj["images"], target, classes=cls)
    run.budget.add("reward", 2 * lat.shape[0])
    keys = idx.numpy() if args.stat_key == "pair" else cls.numpy()
    adv_np, within = make_advantages(args, keys, rewards.numpy(), tracker)
    adv = torch.from_numpy(adv_np).float().to(device)
    stats = {"train_reward": float(rewards.mean()), "adv_std": float(adv_np.std()),
             "within_group_std": within}
    return traj, labels, adv, stats


# ================================================================================================
# Mode 1 -- Progressive Distillation + RL
# ================================================================================================


def run_pd_rl(args, num_steps, base_net, pool, teacher_images, reward_fn, device):
    """Keep the staged halving; replace the supervised loss with the PPO objective.

    At stage k the student samples at n_student steps and is rewarded for matching the stage
    teacher's n_teacher-step sample from the SAME latent, generated on the fly. The final stage
    therefore scores against a reference that is itself a distilled student, which is the recursion
    Progressive Distillation performs. Epochs are split evenly across stages so the total budget
    matches the other rows, and the stage teacher doubles as the KL reference.
    """
    run = B.BaselineRun(args, num_steps, pool, teacher_images, reward_fn, device)
    run.extra_meta = {"plugin_mode": args.mode}

    stages = []
    n = args.pd_start_steps
    while n > num_steps:
        stages.append((n, max(n // 2, num_steps)))
        n = max(n // 2, num_steps)
    if not stages:
        stages = [(2 * num_steps, num_steps)]
    print(f"[pd+rl] stages (teacher_steps -> student_steps): {stages}")

    stage_teacher = copy.deepcopy(base_net).to(device).eval().requires_grad_(False)
    student, trainable = B.build_student(base_net, args, device, args.lora_rank, args.lora_alpha,
                                         args.lora_targets, "pd+rl-student")
    run.calibrate(student)
    optimizer = B.make_optimizer(args, trainable)
    tracker = T.PerKeyStatTracker(args.stat_buffer, args.stat_min_count)

    epochs_per_stage = max(1, args.num_epochs // len(stages))
    epoch, stop = 0, False
    for stage_i, (n_teacher, n_student) in enumerate(stages):
        if stop:
            break
        stage_sigmas = T.karras_sigmas(n_student + 1, args.sigma_min, args.sigma_max, args.rho,
                                       device, end_at_sigma_min=True)
        ref_sigmas = T.karras_sigmas(n_teacher + 1, args.sigma_min, args.sigma_max, args.rho,
                                     device, end_at_sigma_min=True)
        policy = SamplerPolicy("ancestral", stage_sigmas, args.eta)
        print(f"[pd+rl] stage {stage_i + 1}/{len(stages)}: {n_teacher} -> {n_student} steps")

        for _ in range(epochs_per_stage):
            if run.over_budget():
                stop = True
                break
            run.epoch_start()
            student.eval()          # dropout note at the top of this file
            acc = defaultdict(list)
            for _ in range(args.num_batches_per_epoch):
                idx, lat, cls, labels = sample_group_batch(args, run, pool, student.label_dim,
                                                           device)
                with torch.no_grad():
                    ref = T.student_sample_det(stage_teacher, lat, labels, ref_sigmas, eta=0.0)
                    run.budget.add("unet", lat.shape[0] * n_teacher, is_nfe=True)
                    ref_u8 = ((ref.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu()
                del ref

                traj = policy.rollout(student, stage_teacher, lat, labels,
                                      on_cpu=bool(args.traj_on_cpu))
                run.budget.add("unet", lat.shape[0] * policy.n, is_nfe=True)
                run.budget.add("unet", lat.shape[0] * traj["scored_steps"])
                rewards, _ = reward_fn(traj["images"], ref_u8, classes=cls)
                run.budget.add("reward", 2 * lat.shape[0])
                traj["images"] = None          # the reward is scored; the sample is dead weight
                keys = idx.numpy() if args.stat_key == "pair" else cls.numpy()
                adv_np, within = make_advantages(args, keys, rewards.numpy(), tracker)
                adv = torch.from_numpy(adv_np).float().to(device)

                for _ in range(args.inner_epochs):
                    optimizer.zero_grad(set_to_none=True)
                    loss, st = ppo_loss(policy, student, traj, labels, adv, args,
                                        budget=run.budget, device=device)
                    torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                    optimizer.step()
                    acc["loss"].append(loss)
                    for k, v in st.items():
                        acc[k].append(v)
                acc["train_reward"].append(float(rewards.mean()))
                acc["adv_std"].append(float(adv_np.std()))
                acc["within_group_std"].append(within)
                del traj

            run.log_epoch(epoch, student, optimizer,
                          {**{k: v for k, v in acc.items()},
                           "stage": stage_i, "stage_teacher_steps": n_teacher})
            epoch += 1

        stage_teacher = copy.deepcopy(student).eval().requires_grad_(False)

    run.finish()


# ================================================================================================
# Mode 2 -- Consistency Distillation + RL
# ================================================================================================


def run_cd_rl(args, num_steps, base_net, pool, teacher_images, reward_fn, device):
    """Keep the multistep consistency sampler and the EMA target; replace the distance with PPO.

    With the consistency distance gone the EMA target has no loss to serve, so it becomes the KL
    reference: the policy is pulled toward its own slow-moving average rather than toward the
    frozen teacher. Set --kl_coeff 0 to drop it and isolate the sampler change.
    """
    run = B.BaselineRun(args, num_steps, pool, teacher_images, reward_fn, device)
    run.extra_meta = {"plugin_mode": args.mode, "sampler": "consistency_multistep"}

    student, trainable = B.build_student(base_net, args, device, args.lora_rank, args.lora_alpha,
                                         args.lora_targets, "cd+rl-student")
    target_net = copy.deepcopy(student).to(device).eval().requires_grad_(False)
    run.calibrate(student)
    optimizer = B.make_optimizer(args, trainable)
    tracker = T.PerKeyStatTracker(args.stat_buffer, args.stat_min_count)
    policy = SamplerPolicy("consistency", run.sigmas, args.eta)

    def cd_eval(st, lat, lbl):
        """Evaluation must use the sampler the policy was trained on."""
        with torch.no_grad():
            x = lat * run.sigmas[0]
            for i in range(policy.n):
                mean, std = policy.step(st, x, i, lbl)
                x = mean if std <= 0 else mean + std * torch.randn_like(mean)
            return x
    run.sample_for_eval = cd_eval

    for epoch in range(args.num_epochs):
        if run.over_budget():
            break
        run.epoch_start()
        student.eval()
        acc = defaultdict(list)
        for _ in range(args.num_batches_per_epoch):
            traj, labels, adv, stats = rollout_score_advantage(
                args, run, pool, policy, student, target_net, reward_fn, tracker, device,
                teacher_images=teacher_images)
            traj["images"] = None
            for _ in range(args.inner_epochs):
                optimizer.zero_grad(set_to_none=True)
                loss, st = ppo_loss(policy, student, traj, labels, adv, args,
                                    budget=run.budget, device=device)
                torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                optimizer.step()
                acc["loss"].append(loss)
                for k, v in st.items():
                    acc[k].append(v)
            for k, v in stats.items():
                acc[k].append(v)
            del traj

            with torch.no_grad():
                for pt, ps in zip(target_net.parameters(), student.parameters()):
                    pt.mul_(args.cd_ema).add_(ps.detach(), alpha=1 - args.cd_ema)

        run.log_epoch(epoch, student, optimizer, {k: v for k, v in acc.items()})

    run.finish()


# ================================================================================================
# Mode 3 -- DMD2 + RL
# ================================================================================================


def run_dmd2_rl(args, num_steps, base_net, pool, teacher_images, reward_fn, device):
    """DMD2 unchanged, with the PPO surrogate added to the generator loss.

    The fake-score network, the two time-scale schedule, the GAN head and backward simulation are
    kept exactly as in the DMD2 baseline. The generator update computes the DMD2 loss on a
    backward-simulated sample and backpropagates it, then accumulates --rl_weight times the PPO
    surrogate from a separate stochastic rollout into the same gradient buffers before the single
    optimizer step. The two terms are backpropagated separately so their activations never coexist;
    the resulting gradient is the same as one backward through their sum. Only one inner epoch of
    the surrogate is used per generator step, since the DMD2 term is defined at the current
    parameters.
    """
    run = B.BaselineRun(args, num_steps, pool, teacher_images, reward_fn, device)
    run.extra_meta = {"plugin_mode": args.mode}

    real_net = copy.deepcopy(base_net).to(device).eval().requires_grad_(False)
    gen, gen_params = B.build_student(base_net, args, device, args.lora_rank, args.lora_alpha,
                                      args.lora_targets, "dmd2+rl-generator")
    fake, fake_params = B.build_student(base_net, args, device, args.aux_lora_rank,
                                        args.lora_alpha, args.lora_targets, "dmd2+rl-fake-score")

    disc, disc_params, tap = None, [], None
    if args.dmd_gan_weight > 0:
        tap = B.FeatureTap(fake, args.disc_layer_regex)
        with torch.no_grad():
            probe = torch.zeros(1, gen.img_channels, gen.img_resolution, gen.img_resolution,
                                device=device)
            lbl = T.one_hot_labels(torch.zeros(1, dtype=torch.long), gen.label_dim, device)
            B.denoise(fake, probe, 1.0, lbl)
        disc = B.DiscHead(tap.feat.shape[1]).to(device)
        disc_params = list(disc.parameters())

    run.calibrate(gen, extra_nets=[("fake_unet", fake)])
    opt_g = B.make_optimizer(args, gen_params)
    opt_d = B.make_optimizer(args, fake_params + disc_params,
                             lr=args.aux_lr * (args.disc_lr_mult if args.dmd_gan_weight > 0 else 1.0))
    tracker = T.PerKeyStatTracker(args.stat_buffer, args.stat_min_count)
    policy = SamplerPolicy("ancestral", run.sigmas, args.eta)

    def rand_sigma(b):
        lo, hi = math.log(args.dmd_sigma_lo), math.log(args.dmd_sigma_hi)
        return torch.exp(torch.rand(b, device=device) * (hi - lo) + lo)

    for epoch in range(args.num_epochs):
        if run.over_budget():
            break
        run.epoch_start()
        gen.eval()          # dropout note above; requires_grad is what matters, not the flag
        acc = defaultdict(list)

        for _ in range(args.num_batches_per_epoch):
            # ---------------------------------------------------------------- fake score updates
            for _ in range(args.dmd_fake_updates):
                idx, lat, cls, labels = sample_group_batch(args, run, pool, gen.label_dim, device)
                with torch.no_grad():
                    x0, nfe = B.generator_sample(gen, lat, labels, run.sigmas, grad_step=None,
                                                 return_nfe=True)
                    x0 = x0.detach()
                    run.budget.add("unet", lat.shape[0] * nfe, is_nfe=True)

                sig = rand_sigma(x0.shape[0])
                x_t = x0 + sig.view(-1, 1, 1, 1) * torch.randn_like(x0)

                opt_d.zero_grad(set_to_none=True)
                pred = B.denoise(fake, x_t, sig, labels)
                run.budget.add("fake_unet", x0.shape[0], backward=True)
                loss_d = F.mse_loss(pred, x0)

                if args.dmd_gan_weight > 0:
                    logit_fake = disc(tap.feat)
                    real_imgs = (T.to_unit(teacher_images[idx]).to(device) * 2 - 1)
                    sig_r = rand_sigma(real_imgs.shape[0])
                    B.denoise(fake, real_imgs + sig_r.view(-1, 1, 1, 1)
                              * torch.randn_like(real_imgs), sig_r, labels)
                    run.budget.add("fake_unet", real_imgs.shape[0], backward=True)
                    logit_real = disc(tap.feat)
                    loss_d = loss_d + args.dmd_gan_weight * (
                        F.relu(1 - logit_real).mean() + F.relu(1 + logit_fake).mean())

                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(fake_params + disc_params, args.max_grad_norm)
                opt_d.step()
                acc["loss_fake"].append(float(loss_d))

            # ------------------------------------------------------------------ generator update
            idx, lat, cls, labels = sample_group_batch(args, run, pool, gen.label_dim, device)
            grad_step = torch.randint(0, num_steps, (1,)).item() if num_steps > 1 else 0

            opt_g.zero_grad(set_to_none=True)
            x0, nfe = B.generator_sample(gen, lat, labels, run.sigmas, grad_step=grad_step,
                                         return_nfe=True)
            run.budget.add("unet", lat.shape[0] * max(nfe - 1, 0), is_nfe=True)
            run.budget.add("unet", lat.shape[0], backward=True, is_nfe=True)

            sig = rand_sigma(x0.shape[0])
            x_t = x0 + sig.view(-1, 1, 1, 1) * torch.randn_like(x0)
            with torch.no_grad():
                d_real = B.denoise(real_net, x_t, sig, labels)
                run.budget.add("unet", x0.shape[0])
                if args.dmd_guidance != 1.0:
                    d_uncond = B.denoise(real_net, x_t, sig, torch.zeros_like(labels))
                    d_real = d_uncond + args.dmd_guidance * (d_real - d_uncond)
                    run.budget.add("unet", x0.shape[0])
                d_fake = B.denoise(fake, x_t, sig, labels)
                run.budget.add("fake_unet", x0.shape[0])
                g = (d_fake - d_real)
                g = g / (d_real - x0).abs().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
                g = torch.nan_to_num(g)
            loss_dmd = 0.5 * F.mse_loss(x0, (x0 - g).detach(), reduction="mean")

            if args.dmd_gan_weight > 0:
                sig_g = rand_sigma(x0.shape[0])
                with B.FreezeParams(fake_params):
                    B.denoise(fake, x0 + sig_g.view(-1, 1, 1, 1) * torch.randn_like(x0), sig_g,
                              labels)
                    run.budget.add("fake_unet", x0.shape[0], backward=True)
                    loss_dmd = loss_dmd - args.dmd_gan_weight * disc(tap.feat).mean()

            # The DMD2 graph is released here, BEFORE the PPO rollout builds its own. Gradients
            # accumulate into gen_params; opt_g.step() below applies both terms at once.
            loss_dmd_val = float(loss_dmd)
            loss_dmd.backward()
            del loss_dmd, x0, x_t, d_real, d_fake, g

            traj, rl_labels, adv, stats = rollout_score_advantage(
                args, run, pool, policy, gen, real_net, reward_fn, tracker, device,
                teacher_images=teacher_images)
            traj["images"] = None
            loss_rl, st = ppo_loss(policy, gen, traj, rl_labels, adv, args, budget=run.budget,
                                   weight=args.rl_weight, device=device)
            del traj

            torch.nn.utils.clip_grad_norm_(gen_params, args.max_grad_norm)
            opt_g.step()
            # The -gan term backpropagates into the discriminator head too; drop those grads so
            # they cannot leak into the next opt_d.step().
            if args.dmd_gan_weight > 0:
                opt_d.zero_grad(set_to_none=True)

            acc["loss"].append(loss_dmd_val + args.rl_weight * loss_rl)
            acc["loss_dmd"].append(loss_dmd_val)
            acc["loss_rl"].append(loss_rl)
            for k, v in {**stats, **st}.items():
                acc[k].append(v)

        run.log_epoch(epoch, gen, opt_g, {k: v for k, v in acc.items()})

    run.finish()


# ================================================================================================
# Main
# ================================================================================================


MODES = {"pd+rl": run_pd_rl, "cd+rl": run_cd_rl, "dmd2+rl": run_dmd2_rl}


def main():
    args = parse_args()
    global T, B
    B = load_module(args.baselines_script, "redif_baselines")
    T = load_module(args.train_script, "redif_train")
    B.T = T                              # the baselines module resolves T inside its own main()
    B.build_run_name = build_run_name     # BaselineRun builds its leaf directory from this

    if args.aux_lr <= 0:
        args.aux_lr = 3e-4 if args.aux_lora_rank > 0 else 1e-5
    if args.mode != "cd+rl" and args.eta <= 0:
        raise ValueError("--eta must be > 0: the ancestral sampler needs injected noise for the "
                         "policy to have a density, and PPO needs that density.")
    if args.kl_coeff > 0 and args.kl_style == "coco_latent":
        print("[warn] --kl_style coco_latent reproduces the ReDiF default, in which the KL term is "
              "a batch constant with NO gradient. It will be logged but will not regularize the "
              "policy. Use --kl_style per_step_ref if you want it to.")
    if args.train_batch_size and args.train_batch_size > args.sample_batch_size:
        print(f"[warn] --train_batch_size {args.train_batch_size} > --sample_batch_size "
              f"{args.sample_batch_size}; clamping to the rollout batch size.")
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
    print(f"[init] mode={args.mode}, student step counts {steps_list}, "
          f"logs -> {os.path.abspath(args.output_dir)}")
    print(f"[init] PPO microbatch: {args.train_batch_size or args.sample_batch_size} of "
          f"{args.sample_batch_size}; backward per (step, microbatch)")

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

    base_net = copy.deepcopy(teacher).cpu()
    base_net.use_fp16 = bool(args.student_fp16)
    del teacher
    torch.cuda.empty_cache()

    reward_fn = T.RewardBank(args, device)

    for num_steps in steps_list:
        MODES[args.mode](args, num_steps, base_net, pool, teacher_images, reward_fn, device)

    print("[done] all runs finished")


if __name__ == "__main__":
    main()