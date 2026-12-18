"""
scripts/SD/train_plugin_coco.py -- ReDiF's PPO procedure plugged into existing distillation
methods on the Stable Diffusion v1.5 / COCO branch. The SD counterpart of
train_plugin_imagenet_edm.py, and the source of section (b) of Table `tab:plugin_results`.

MODES
    --mode pd+rl     Progressive Distillation's structural change is kept -- the schedule is
                     halved stage by stage and the student of one stage becomes the teacher of
                     the next -- and its step-wise regression loss is replaced by the PPO
                     objective over the same halved sampler. The reward compares the student's
                     terminal image with the STAGE teacher's, so the recursion is what changes,
                     not the supervision target.
    --mode cd+rl     Consistency Distillation's structural change is kept: the student samples
                     with the consistency multistep sampler (predict x0, renoise to the next
                     timestep) and an EMA target network is maintained. The consistency distance
                     is replaced by PPO. Because that sampler is not DDIM, its transition
                     log-probability is computed explicitly here rather than through
                     ddim_step_with_logprob.
    --mode dmd2+rl   DMD2 keeps the standard sampler and its auxiliary fake-score network. Its
                     loss is optimized JOINTLY with the PPO surrogate under --rl_weight, exactly
                     as in the EDM branch: one backward over loss_dmd + w * loss_rl.

WHAT IS HELD FIXED AGAINST THE BASELINE ARM
    Student initialization, LoRA configuration, sampler, prompt source and ordering (given a
    seed), student step count, batch, and the stopping rule. The learning rate is NOT shared:
    a clipped PPO surrogate and a step-wise regression target do not tolerate the same step
    size, and the value used by each arm is recorded in cost.json. See app:baseline_lr.

    Both arms of a pair must be run with the same seeds or the comparison is unpaired;
    make_plugin_table.py warns when they are not.

A NOTE ON GUIDANCE
    config.train.cfg controls whether the PPO update reproduces classifier-free guidance. If the
    rollout ran with guidance_scale > 1 and the update recomputes the log-probability from the
    conditional branch alone, the importance ratio is not 1 even before the first optimizer step
    (Remark rem:guidance in the paper). This script inherits the same flag and the same
    `ratio_t0` diagnostic: if that number is not 1.0 to about 1e-6 on the first inner epoch, the
    update is not evaluating the policy that produced the actions.

USAGE
    python scripts/SD/train_plugin_coco.py --mode cd+rl --seed 24 \
        --config config/distill_clip.py --rl_weight 1.0

NOTE: this file has not been executed against a GPU here. Treat the first run of each mode as a
smoke test: check that ratio_t0 ~ 1.0, that the loss is finite, and that flops.json is non-zero.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from absl import app, flags
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed

# The two halves of the harness. Importing train_baselines_coco also executes its flag
# definitions, which in turn import train_ppo_coco's -- hence the _define guard there and the
# one below. Never redefine a flag either module already owns.
import train_baselines_coco as B
import train_ppo_coco as T
from ddpo_pytorch.diffusers_patch.ddim_with_logprob import ddim_step_with_logprob
from ddpo_pytorch.diffusers_patch.pipeline_with_logprob import pipeline_with_logprob
from ddpo_pytorch.rewards import get_reward_fn
from ddpo_pytorch.stat_tracking import PerPromptStatTracker

logger = get_logger(__name__)
FLAGS = flags.FLAGS

# train_baselines_coco marks --method required at module level, and importing it inherits that
# requirement here even though this script is driven by --mode. Give the inherited flag a valid
# default so its validator passes; it is never read on this code path. (The alternative is to
# move that mark_flag_as_required into train_baselines_coco's __main__ guard, which is the
# cleaner fix if you are willing to edit both files.)
if "method" in FLAGS and FLAGS["method"].default is None:
    FLAGS.set_default("method", "dmd2")

B._define("enum", "mode", None, "Which baseline to augment with PPO.",
          enum_values=["pd+rl", "cd+rl", "dmd2+rl"])
B._define("float", "rl_weight", 1.0,
          "Weight on the PPO surrogate when it is ADDED to a baseline loss (dmd2+rl). Ignored "
          "by the structural modes, which replace the loss rather than adding to it. Calibrate "
          "it: loss_dmd is a normalised MSE and loss_rl is a clipped surrogate, and there is no "
          "reason for their scales to match. The per-epoch log reports both separately.")
B._define("integer", "pd_start_steps", 64,
          "Progressive Distillation: step count the halving starts from. Must be a power-of-two "
          "multiple of config.student.num_steps.")
B._define("float", "ema_decay", 0.95, "cd+rl: EMA decay of the consistency target network.")

# Per-mode learning rate, kept here rather than in the launcher so app:baseline_lr has one source.
DEFAULT_LR = {"pd+rl": 3e-4, "cd+rl": 3e-4, "dmd2+rl": 5e-5}
AUX_LR = 1e-4


# --------------------------------------------------------------------------------------------
# Samplers that also return a transition log-probability
# --------------------------------------------------------------------------------------------

def _gauss_logprob(sample, mean, std):
    """Diagonal Gaussian log-density, summed over all non-batch dims (as in ddim_with_logprob)."""
    var = std ** 2
    lp = -((sample.detach() - mean) ** 2) / (2 * var) - torch.log(std) - float(np.log(np.sqrt(2 * np.pi)))
    return lp.mean(dim=tuple(range(1, lp.ndim)))


def consistency_step(scheduler, noise_pred, t, t_prev, latent, device, prev_sample=None):
    """One consistency multistep transition: predict x0, then renoise to t_prev.

    Returns (sample, log_prob). This is a genuine Gaussian policy -- the renoising noise IS the
    stochasticity -- so PPO's importance ratio is well defined, which is the requirement the
    MDP construction of Section 3.2 places on the sampler.
    """
    a_t = B.alphas(scheduler, t, device)
    x0 = B.eps_to_x0(latent, noise_pred, a_t)
    if t_prev is None:                       # final step lands on x0 itself, deterministic
        return x0, torch.zeros(latent.shape[0], device=device)
    a_p = B.alphas(scheduler, t_prev, device)
    mean = a_p.sqrt() * x0
    std = (1 - a_p).sqrt().clamp_min(1e-6)
    if prev_sample is None:
        prev_sample = mean + std * torch.randn_like(mean)
    return prev_sample, _gauss_logprob(prev_sample, mean, std)


def rollout_consistency(ctx, emb, unc, shared, steps):
    """Sample a full consistency-multistep trajectory, recording latents and log-probs."""
    cfg, student, meter = ctx["config"], ctx["student"], ctx["meter"]
    device, sched = ctx["device"], ctx["student"].scheduler
    sched.set_timesteps(steps, device=device)
    ts = sched.timesteps
    B_ = shared.shape[0]

    x = shared.clone()
    lats, lps, tt = [x], [], []
    for i, t in enumerate(ts):
        e = B.unet_eps(ctx["unet"], x, t, emb, unc, cfg.sample.guidance_scale,
                       meter, "unet", B_)
        t_prev = ts[i + 1] if i + 1 < len(ts) else None
        x, lp = consistency_step(sched, e, t, t_prev, x, device)
        lats.append(x)
        lps.append(lp)
        tt.append(t.expand(B_) if torch.is_tensor(t) and t.dim() == 0 else t)
    return (torch.stack(lats, dim=1), torch.stack(lps, dim=1),
            torch.stack(tt, dim=1) if tt else None)


def logprob_consistency(ctx, lat, next_lat, t, t_prev, emb, unc):
    """Recompute the log-probability of an observed consistency transition under the current
    policy -- the update-side counterpart of rollout_consistency."""
    cfg, meter = ctx["config"], ctx["meter"]
    e = B.unet_eps(ctx["unet"], lat, t, emb, unc, cfg.sample.guidance_scale,
                   meter, "unet", lat.shape[0], backward=True)
    _, lp = consistency_step(ctx["student"].scheduler, e, t, t_prev, lat, ctx["device"],
                             prev_sample=next_lat)
    return lp


# --------------------------------------------------------------------------------------------
# Rollout (all modes)
# --------------------------------------------------------------------------------------------

@torch.no_grad()
def collect_rollout(ctx, prompts):
    """One rollout batch: teacher reference, student trajectory, reward, log-probs."""
    cfg, meter, acc = ctx["config"], ctx["meter"], ctx["accelerator"]
    student, teacher, mode = ctx["student"], ctx["teacher"], ctx["mode"]
    device = ctx["device"]
    n = len(prompts)
    cfg_mult = 2 if cfg.sample.guidance_scale > 1.0 else 1

    emb, unc = B.encode_prompts(student, prompts, device, cfg.sample.guidance_scale > 1.0)
    shared = T.sample_shared_initial_latent(student, n, emb.dtype, device, ctx["generator"])

    # Reference the reward is measured against. For pd+rl this is the STAGE teacher, which is
    # what makes the run progressive rather than a plain distillation with a shorter schedule.
    ref_pipe = ctx.get("stage_teacher_pipe") or teacher
    ref_steps = ctx.get("stage_teacher_steps", cfg.sample.num_steps)
    with acc.autocast():
        ref_images, _, _, _ = pipeline_with_logprob(
            ref_pipe, prompt_embeds=emb, num_inference_steps=ref_steps,
            guidance_scale=cfg.sample.guidance_scale, eta=cfg.sample.eta,
            latents=shared.clone(), output_type="pt", return_all_latents=True)
    meter.budget.add("unet_teacher", n * ref_steps * cfg_mult)

    steps = ctx["student_steps"]
    student.unet.eval()
    with acc.autocast():
        if mode == "cd+rl":
            lats, lps, ts = rollout_consistency(ctx, emb, unc, shared, steps)
            x0 = lats[:, -1]
            images = student.vae.decode(x0 / student.vae.config.scaling_factor).sample
        else:
            images, _, lat_list, lp_list = pipeline_with_logprob(
                student, prompt_embeds=emb, num_inference_steps=steps,
                guidance_scale=cfg.sample.guidance_scale, eta=cfg.sample.eta,
                latents=shared.clone(), output_type="pt", return_all_latents=True)
            lats = torch.stack(lat_list, dim=1)
            lps = torch.stack(lp_list, dim=1)
            ts = student.scheduler.timesteps.repeat(n, 1)
            meter.budget.add("unet", n * steps * cfg_mult, is_nfe=True)
    student.unet.train()
    meter.budget.add("vae_decode", 2 * n)

    rewards_raw, details = ctx["reward_fn"](images, ref_images, prompts)
    meter.budget.add("reward", 2 * n)
    rewards = T.rewards_to_tensor(rewards_raw, device)

    return {"prompts": prompts, "prompt_embeds": emb, "uncond_embeds": unc,
            "latents": lats, "old_log_probs": lps, "timesteps": ts,
            "rewards": rewards, "student_x0": lats[:, -1].clone(),
            "shared_latent": shared,
            "kl": T.latent_kl(lats[:, -1], lats[:, -1]) * 0.0,
            "details": details}


# --------------------------------------------------------------------------------------------
# PPO surrogate on one (sample, timestep)
# --------------------------------------------------------------------------------------------

def ppo_step_loss(ctx, batch, j, gather_idx):
    cfg, mode = ctx["config"], ctx["mode"]
    lat_j = batch["latents"][gather_idx, j]
    nxt_j = batch["latents"][gather_idx, torch.clamp(j + 1, max=batch["latents"].shape[1] - 1)]
    t_j = batch["timesteps"][gather_idx, j]
    old_lp = batch["old_log_probs"][gather_idx, j]

    if mode == "cd+rl":
        sched = ctx["student"].scheduler
        all_t = sched.timesteps
        idx = torch.clamp(j + 1, max=len(all_t) - 1)
        t_prev = all_t.to(t_j.device)[idx]
        new_lp = logprob_consistency(ctx, lat_j, nxt_j, t_j, t_prev,
                                     batch["prompt_embeds"], batch["uncond_embeds"])
    else:
        noise_pred = B.unet_eps(ctx["unet"], lat_j, t_j, batch["prompt_embeds"],
                                batch["uncond_embeds"] if cfg.train.cfg else None,
                                cfg.sample.guidance_scale if cfg.train.cfg else 1.0,
                                ctx["meter"], "unet", lat_j.shape[0], backward=True)
        _, new_lp = ddim_step_with_logprob(ctx["student"].scheduler, noise_pred, t_j, lat_j,
                                           eta=cfg.sample.eta, prev_sample=nxt_j)

    adv = batch["advantages"]
    ratio = torch.exp(new_lp - old_lp)
    s1 = -adv * ratio
    s2 = -adv * torch.clamp(ratio, 1.0 - cfg.train.clip_range, 1.0 + cfg.train.clip_range)
    return torch.mean(torch.maximum(s1, s2)), ratio


# --------------------------------------------------------------------------------------------

def main(_):
    config = FLAGS.config
    mode = FLAGS.mode
    if FLAGS.seed >= 0:
        config.seed = FLAGS.seed
    num_epochs = FLAGS.num_epochs if FLAGS.num_epochs > 0 else config.num_epochs
    run_name = FLAGS.run_name or f"{mode.replace('+', '-')}_M{config.student.num_steps}_" \
                                 f"lr{DEFAULT_LR[mode]:g}_bs{config.sample.batch_size}" \
                                 f"x{config.sample.num_batches_per_epoch}_" \
                                 f"ep{num_epochs}_seed{config.seed}"

    accelerator = Accelerator(
        mixed_precision=config.mixed_precision,
        gradient_accumulation_steps=config.train.gradient_accumulation_steps,
    )
    set_seed(config.seed, device_specific=True)
    device = accelerator.device

    meter = B.CostMeter(device)
    meter.start_setup()
    outdir = T.unique_run_dir(os.path.join(FLAGS.output_root, run_name))
    os.makedirs(outdir, exist_ok=True)
    stats_path = os.path.join(outdir, "training_stats.txt")
    logger.info(f"run dir: {outdir}")

    teacher, student, unet = B.make_pipelines(config, accelerator, logger)
    lr = DEFAULT_LR[mode]
    optimizer = torch.optim.AdamW(
        unet.parameters(), lr=lr,
        betas=(config.train.adam_beta1, config.train.adam_beta2),
        weight_decay=config.train.adam_weight_decay, eps=config.train.adam_epsilon)
    unet, optimizer = accelerator.prepare(unet, optimizer)
    teacher.to(device)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(
        accelerator.mixed_precision, torch.float32)
    student.vae.to(device, dtype=dtype)
    student.text_encoder.to(device, dtype=dtype)
    if config.use_lora:
        student.unet.to(device, dtype=dtype)
    if FLAGS.attention_slicing:
        for p in (student, teacher):
            try:
                p.enable_attention_slicing(); p.enable_vae_slicing()
            except Exception:                                          # noqa: BLE001
                pass

    ctx = {"config": config, "student": student, "teacher": teacher, "unet": unet,
           "device": device, "meter": meter, "accelerator": accelerator,
           "optimizer": optimizer, "mode": mode,
           "student_steps": config.student.num_steps}
    ctx["reward_fn"] = get_reward_fn(list(config.reward_types), teacher, student)
    ctx["eval_reward_fn"] = ctx["reward_fn"]

    fairness_exceptions = [
        f"{mode}: learning rate {lr:g}, not shared with its baseline arm (a clipped PPO "
        "surrogate and a step-wise regression target do not tolerate the same step size)."]

    # ---- mode-specific structure, taken from the baseline it augments --------------------
    if mode == "pd+rl":
        stages, s = [], FLAGS.pd_start_steps
        while s > config.student.num_steps:
            stages.append(s); s //= 2
        stages.append(config.student.num_steps)
        ctx["pd_stages"] = stages
        ctx["stage_idx"] = 0
        ctx["student_steps"] = stages[0]
        # the stage teacher starts as the real teacher, then becomes the previous stage student
        ctx["stage_teacher_pipe"] = teacher
        ctx["stage_teacher_steps"] = config.sample.num_steps
        logger.info(f"progressive stages: {stages}")
    if mode == "cd+rl":
        ctx["ema_unet"] = copy.deepcopy(student.unet).requires_grad_(False).to(device, dtype=dtype)
        fairness_exceptions.append(
            "cd+rl: sampled and scored with the consistency multistep sampler, not DDIM. Its "
            "baseline arm must be evaluated with the same sampler or the pair is not a "
            "comparison.")
    if mode == "dmd2+rl":
        fake_pipe = T.load_pipeline_robust(config.student.model, config.student.revision, logger)
        from diffusers import DDIMScheduler
        fake_pipe.scheduler = DDIMScheduler.from_config(fake_pipe.scheduler.config)
        fake_unet = B.build_lora_unet(fake_pipe) if config.use_lora else fake_pipe.unet
        fake_pipe.unet.to(device, dtype=dtype)
        fake_opt = torch.optim.AdamW(fake_unet.parameters(), lr=AUX_LR)
        fake_unet, fake_opt = accelerator.prepare(fake_unet, fake_opt)
        ctx["fake_unet"], ctx["fake_opt"] = fake_unet, fake_opt
        if FLAGS.attention_slicing:
            try:
                fake_pipe.enable_attention_slicing()
            except Exception:                                          # noqa: BLE001
                pass
        fairness_exceptions.append(
            "dmd2+rl: GAN term omitted (needs real images), as in the dmd2 baseline; both arms "
            "of this pair are therefore a lower bound on DMD2.")
        fairness_exceptions.append(
            f"dmd2+rl: PPO surrogate added to the DMD2 loss with rl_weight={FLAGS.rl_weight:g}; "
            "the two terms are logged separately so their relative scale can be checked.")

    # ---- FLOP calibration on real shapes --------------------------------------------------
    with torch.no_grad():
        h = student.unet.config.sample_size
        dl = torch.randn(1, student.unet.config.in_channels, h, h, device=device, dtype=dtype)
        de = torch.randn(1, student.tokenizer.model_max_length,
                         student.unet.config.cross_attention_dim, device=device, dtype=dtype)
        meter.budget.calibrate("unet", student.unet, (dl, torch.tensor([1], device=device)),
                               {"encoder_hidden_states": de})
        meter.budget.calibrate("vae_decode", student.vae.decoder, (dl,))

    stat_tracker = PerPromptStatTracker(config.per_prompt_stat_tracking.buffer_size,
                                        config.per_prompt_stat_tracking.min_count)
    prompts_iter = B._prompt_iterator(config, FLAGS)
    num_train_timesteps = max(1, int(ctx["student_steps"] * config.train.timestep_fraction))

    meter.start_training()
    epoch, stop = 0, False
    best_reward, best_epoch = -float("inf"), -1

    while not stop:
        # ---------------- progressive stage advance ----------------
        if mode == "pd+rl" and ctx["pd_stages"]:
            per_stage = max(1, num_epochs // len(ctx["pd_stages"]))
            idx = min(epoch // per_stage, len(ctx["pd_stages"]) - 1)
            if idx != ctx["stage_idx"]:
                # the student we just finished becomes the teacher of the next stage
                ctx["stage_teacher_pipe"] = copy.deepcopy(student)
                ctx["stage_teacher_pipe"].unet.requires_grad_(False)
                ctx["stage_teacher_steps"] = ctx["student_steps"]
                ctx["stage_idx"] = idx
                ctx["student_steps"] = ctx["pd_stages"][idx]
                num_train_timesteps = max(1, int(ctx["student_steps"] *
                                                 config.train.timestep_fraction))
                logger.info(f"progressive: stage {idx}, student now at "
                            f"{ctx['student_steps']} steps")

        # ---------------- rollout ----------------
        batches, all_rewards, all_prompts = [], [], []
        for _ in range(config.sample.num_batches_per_epoch):
            prompts = [next(prompts_iter) for _ in range(config.sample.batch_size)]
            ctx["generator"] = torch.Generator(device=device).manual_seed(
                config.seed + epoch * 100_003 + accelerator.process_index)
            b = collect_rollout(ctx, prompts)
            batches.append(b)
            all_rewards.append(b["rewards"])
            all_prompts.extend(prompts)

        rewards_cat = torch.cat(all_rewards).cpu().numpy()
        adv = stat_tracker.update(np.array(all_prompts), rewards_cat)
        adv = np.clip(adv, -config.train.adv_clip_max, config.train.adv_clip_max)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=device)
        start = 0
        for b in batches:
            k = b["rewards"].shape[0]
            b["advantages"] = adv_t[start:start + k]
            start += k

        # ---------------- update ----------------
        info = defaultdict(list)
        for inner in range(config.train.num_inner_epochs):
            for bi, batch in enumerate(batches):
                bsz = batch["latents"].shape[0]
                perm = torch.stack([torch.randperm(num_train_timesteps, device=device)
                                    for _ in range(bsz)])
                gidx = torch.arange(bsz, device=device)
                extra = {}

                # DMD2's term is evaluated ONCE per rollout batch, not once per timestep.
                #
                # Two reasons. Memory: keeping the DMD2 graph and the PPO graph alive for a
                # single summed backward means peak VRAM is the sum of the two rather than the
                # larger of them, which is what pushes this mode out of 80 GB at the batch its
                # own baseline fits in. Fairness: the baseline arm takes one DMD2 step per
                # rollout, so evaluating it once per timestep would give the "+RL" arm
                # num_train_timesteps times as many auxiliary updates and the pair would no
                # longer differ only in the added objective.
                #
                # The gradients still sum into the same optimizer before the step, so the two
                # objectives are optimized jointly in the sense the paper claims; they are just
                # not held in memory simultaneously.
                if mode == "dmd2+rl":
                    with accelerator.accumulate(unet):
                        dmd_batch = {"embeds": batch["prompt_embeds"],
                                     "uncond": batch["uncond_embeds"],
                                     "shared_latent": batch["shared_latent"]}
                        with accelerator.autocast():
                            loss_dmd, ex = B.loss_dmd2(dmd_batch, ctx)
                        accelerator.backward(loss_dmd)
                        extra = {"loss_dmd": float(loss_dmd.detach()), **ex}
                        del loss_dmd

                for jj in range(num_train_timesteps):
                    j = perm[:, jj]
                    with accelerator.accumulate(unet):
                        with accelerator.autocast():
                            policy_loss, ratio = ppo_step_loss(ctx, batch, j, gidx)
                        loss = (FLAGS.rl_weight * policy_loss) if mode == "dmd2+rl" \
                            else policy_loss
                        if mode == "dmd2+rl":
                            extra["loss_rl"] = float(policy_loss.detach())

                        accelerator.backward(loss)
                        if accelerator.sync_gradients:
                            accelerator.clip_grad_norm_(unet.parameters(),
                                                        config.train.max_grad_norm)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

                    if inner == 0 and bi == 0 and jj == 0:
                        # must be 1.0 to ~1e-6 before any optimizer step of this epoch
                        info["ratio_t0"].append(float(ratio.mean().detach()))
                    info["policy_loss"].append(float(policy_loss.detach()))
                    info["clipfrac"].append(float(torch.mean(
                        (torch.abs(ratio - 1.0) > config.train.clip_range).float()).detach()))
                    for k_, v_ in extra.items():
                        info[k_].append(v_)

        if mode == "cd+rl":
            with torch.no_grad():
                d = FLAGS.ema_decay
                for pe, ps in zip(ctx["ema_unet"].parameters(), student.unet.parameters()):
                    pe.mul_(d).add_(ps, alpha=1 - d)

        epoch += 1
        spent = meter.budget.total_flops() / 1e15
        stop = (spent >= FLAGS.flop_budget_pflops) if FLAGS.flop_budget_pflops > 0 \
            else (epoch >= num_epochs)

        # ---------------- diagnostics (not charged to the FLOP budget) ----------------
        ev = float("nan")
        if (accelerator.is_main_process and FLAGS.eval_images
                and (epoch % max(1, config.eval.freq) == 0 or stop)):
            with B.pause_flops(meter):
                ev = B.run_eval_images(epoch, ctx, outdir)
            if not np.isnan(ev) and ev > best_reward:
                best_reward, best_epoch = ev, epoch
                B.save_student(student, outdir, "best_model", lora_only=bool(config.use_lora))

        if accelerator.is_main_process:
            mean_r = float(rewards_cat.mean())
            mins = (time.time() - meter.t_train_start) / 60.0
            extra_s = " ".join(f"{k}={np.mean(v):.4f}" for k, v in info.items()
                               if k not in ("policy_loss",))
            line = (f"[{mode}] epoch {epoch}/{num_epochs}  M={ctx['student_steps']}  "
                    f"policy_loss={np.mean(info['policy_loss']):.5f}  reward={mean_r:.4f}  "
                    f"eval={ev:.4f}  best={best_reward:.4f}@ep{best_epoch}  "
                    f"PFLOPs={spent:.3f}  {mins:.1f}min  {extra_s}")
            logger.info(line)
            print(line, flush=True)
            with open(stats_path, "a") as f:
                f.write(json.dumps({"epoch": epoch, "student_steps": ctx["student_steps"],
                                    "policy_loss": float(np.mean(info["policy_loss"])),
                                    "train_reward": mean_r, "eval_reward": ev,
                                    "best_reward": best_reward, "best_epoch": best_epoch,
                                    "pflops": spent, "minutes": mins,
                                    **{k: float(np.mean(v)) for k, v in info.items()}}) + "\n")
            with open(os.path.join(outdir, "cost.json"), "w") as f:
                json.dump(meter.summary(epoch, {
                    "method": mode, "variant": mode, "seed": config.seed, "lr": lr,
                    "rl_weight": FLAGS.rl_weight, "use_lora": bool(config.use_lora),
                    "student_steps": ctx["student_steps"],
                    "teacher_steps": config.sample.num_steps,
                    "guidance_scale": config.sample.guidance_scale,
                    "cfg_in_update": bool(config.train.cfg),
                    "effective_batch": (config.sample.batch_size
                                        * config.sample.num_batches_per_epoch
                                        * accelerator.num_processes),
                    "trainable_params": sum(p.numel() for p in unet.parameters()
                                            if p.requires_grad),
                    "stop_rule": ("flop_budget" if FLAGS.flop_budget_pflops > 0
                                  else "num_epochs"),
                    "fairness_exceptions": fairness_exceptions}), f, indent=2)

    if accelerator.is_main_process:
        final = B.save_student(student, outdir, "student_model")
        logger.info(f"final student : {final}")
        if best_epoch > 0:
            logger.info(f"best student  : {os.path.join(outdir, 'best_model')} "
                        f"(epoch {best_epoch}, reward {best_reward:.4f})")
        else:
            logger.warning("no best_model saved -- the eval reward was never available.")
        logger.info(f"per-epoch log : {stats_path}")


if __name__ == "__main__":
    flags.mark_flag_as_required("mode")
    app.run(main)