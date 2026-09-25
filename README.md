# ReDiF: Resource-Efficient Few-Step Diffusion Distillation via Reinforcement Learning

Step distillation framed as **terminal-reward policy optimisation**. A few-step student is
initialised from the teacher and fine-tuned with a PPO clipped surrogate, where the reward is the
representation-space agreement between the student's image and the teacher's image produced from
the *same* initial noise and the *same* conditioning. No intermediate state is ever given a
target.

The method is **data-free**: no real images are used in training, only the teacher and a pool of
(noise, condition) pairs. Real images enter once, to fix the training length from held-out FID,
and at evaluation.

Two branches are implemented and kept deliberately symmetric:

| Branch | Teacher | Conditioning | Student | Entry point |
|---|---|---|---|---|
| EDM / ImageNet-64 | EDM ADM, 256-step Heun (511 NFE) | 1,000 (noise, class) pairs | 8-step Euler | `scripts/train_ppo_imagenet_edm.py` |
| SD / COCO | Stable Diffusion v1.5, 50-step DDIM, CFG 5.0 | 160 COCO captions | 5-step DDIM | `scripts/train_ppo_coco.py` |

Each branch ships a **direct reward-backpropagation** counterpart (DRaFT / AlignProp style, no
RL) that is identical in every respect except the gradient estimator. That is the controlled
ablation for how much the RL formulation contributes; it is the "Direct backprop." row of the
paper's Table 1.

---

## Results

Single A100, 100 epochs on ImageNet-64 and 20 on COCO. Every baseline is retrained by us on the
same teacher, sampler grid, student step count, conditioning pool and epoch budget, at the
hyperparameters its own paper reports. Full tables and the cost model are in the paper.

| Branch | Method | FID ↓ | Recall ↑ | Coverage ↑ | GPU-h |
|---|---|---|---|---|---|
| ImageNet-64, 256→8 | Teacher, 256 steps | 13.74 | 0.7103 | 0.7831 | — |
| | Teacher, 8 steps | 35.04 | 0.4780 | 0.5326 | — |
| | Consistency Distillation | 22.24 | 0.5387 | 0.6219 | 3.30 |
| | **ReDiF (R₁ = CLIP)** | **18.84** | **0.6265** | **0.8223** | 3.67 |
| | **ReDiF (R₂ = CLIP+DINOv3+PE+LPIPS)** | **18.60** | 0.6221 | 0.8022 | 3.84 |
| COCO, 50→5 | Teacher, 50 steps | 24.59 | 0.2029 | 0.6832 | — |
| | Teacher, 5 steps | 31.45 | 0.1762 | 0.5813 | — |
| | **ReDiF (R₂)** | **26.36** | 0.1896 | **0.6812** | 0.58 |

R₂ is the main reward; R₁ is the single-encoder reference and is the cheaper of the two to
evaluate. ReDiF's Coverage on ImageNet-64 exceeds the 256-step teacher's. Added to the DMD2 loss
rather than replacing it, the terminal reward lowers DMD2's FID from 25.67 to 21.32.

---

## Repository layout

```
config/
  distill_clip.py              ml_collections config for the SD/COCO branch
ddpo_pytorch/
  rewards.py                   reward registry (clip, dino, perception, lpips, mse, kl, ...)
  clip_distill.py              CLIP image-image distillation reward
  stat_tracking.py             advantage standardisation
  diffusers_patch/
    pipeline_with_logprob.py   DDIM sampling that also returns per-step log-probabilities
    ddim_with_logprob.py       the DDIM step, with log-prob of the transition
scripts/
  train_ppo_coco.py            SD/COCO   -- RL (PPO)
  train_draft_coco.py          SD/COCO   -- direct reward backprop (control arm)
  evaluate.py                  SD/COCO   -- FID / CLIP score / PRDC
  train_ppo_imagenet_edm.py    EDM/IN64  -- RL (PPO), self-contained
  train_draft_imagenet_edm.py  EDM/IN64  -- direct reward backprop (control arm)
  eval_imagenet_edm.py         EDM/IN64  -- FID / PRDC / class consistency
  baselines/                   DMD2, progressive, progressive+adversarial, consistency
```

The EDM scripts import each other as libraries (`eval_imagenet_edm.py` and
`train_draft_imagenet_edm.py` both load `train_ppo_imagenet_edm.py`), as do the SD scripts
(`train_draft_coco.py` loads `train_ppo_coco.py`). Sampler, reward, pool, LoRA, plotting,
checkpoint format and compute accounting therefore have exactly one definition each and cannot
drift between arms. **Replace these files as a set, not individually.**

---

## Installation

```bash
git clone <repo> && cd ReDiF
pip install -r requirements.txt
pip install fvcore            # exact FLOP accounting (optional but recommended)
```

The EDM branch additionally needs NVIDIA's EDM repository on the import path, because the
released checkpoint is a `torch_utils.persistence` pickle and cannot be unpickled without it:

```bash
git clone https://github.com/NVlabs/edm
# then pass --edm_repo /path/to/edm, or export PYTHONPATH=$PYTHONPATH:/path/to/edm
```

The teacher checkpoint (`edm-imagenet-64x64-cond-adm.pkl`, ~1.2 GB) is downloaded automatically
on first use into `--ckpt_dir`.

---

## Reproducing the paper

Hyperparameters below are the ones in the paper's implementation table. They follow the Stable
Diffusion configuration of DDPO; nothing was searched.

| | EDM / ImageNet-64 | SD v1.5 / COCO |
|---|---|---|
| Trainable parameters | LoRA rank / alpha 4 / 4, UNet attention (q,k,v,out) | same |
| Learning rate | 3e-4 | 3e-4 |
| PPO clip range ε | 1e-4 | 1e-4 |
| Inner epochs per rollout | 4 | 4 |
| Rollouts per iteration | 32 | 16 |
| Effective batch (no accumulation) | 32 | 8 |
| Epochs / total rollouts | 100 / 3,200 | 20 / 320 |
| KL weight β | 0.02 | 0 |
| Guidance (teacher / student) | — | 5.0 / 5.0 |
| Conditioning pool | 1,000 (noise, class) pairs | 160 prompts |

### EDM / ImageNet-64

```bash
# 1. Synthesise the teacher pool once. Deterministic Heun, so a sample depends only on
#    (z_T, class); one pass over the pool serves every arm and every baseline.
python scripts/train_ppo_imagenet_edm.py --edm_repo /path/to/edm \
    --precompute_only --num_pairs 1000 --teacher_steps 256

# 2. RL distillation into an 8-step student, R2 reward.
python scripts/train_ppo_imagenet_edm.py --edm_repo /path/to/edm \
    --student_steps 8 --reward_fn clip+dino+perception+lpips \
    --lora_rank 4 --lr 3e-4 --clip_range 1e-4 --kl_coeff 0.02 \
    --sample_batch_size 32 --num_batches_per_epoch 1 --num_inner_epochs 4 \
    --num_epochs 100

# 3. Evaluate against real ImageNet-64.
python scripts/eval_imagenet_edm.py --edm_repo /path/to/edm \
    --student_ckpt edm_logs/<run>/steps8/best.pt \
    --real_dir /path/to/imagenet_val_64 --num_real 10000
```

Use `--reward_fn clip` for the R₁ configuration.

### Stable Diffusion / COCO

```bash
python scripts/train_ppo_coco.py --config config/distill_clip.py --prompt_source coco

python scripts/evaluate.py --dataset coco --split val --num_images 5000 \
    --student_model Results_KL/<run>/student_model
```

### Control arm (no RL)

```bash
python scripts/train_draft_imagenet_edm.py --edm_repo /path/to/edm \
    --student_steps 8 --reward_fn clip+dino+perception+lpips \
    --lora_rank 4 --lr 3e-4 --kl_coeff 0 --num_epochs 100

python scripts/train_draft_coco.py --config config/distill_clip.py \
    --prompt_source coco --backprop_steps 1
```

The control arm differentiates through the sampling chain, so it cannot be memory-matched by
default; its backward pass is truncated to the trailing sampler steps that fit in 80 GB, and that
truncation is part of the comparison.

### Step-count sweep

`--student_steps {1,2,4,8,16}` reproduces the sweep behind the choice of 8. Very short horizons
fail in diversity before they fail in FID; 16 does not converge within the epoch budget.

---

## Method

### MDP

One denoising trajectory is one episode. The state is the current latent, the action is the next
latent, and the policy is the Gaussian induced by the sampler:

```
pi_theta(x_{t-1} | x_t, c) = N( mu_theta(x_t, t, c), sigma_t^2 I )
```

`sigma_t` is set by `eta` (DDIM) or by the ancestral split `sigma_to^2 = sigma_down^2 +
sigma_up^2` (EDM). `eta = 0` gives a deterministic sampler with a zero-variance policy and hence
**no policy gradient at all**, so training requires `eta > 0` while deployment and all reported
metrics use `eta = 0`.

### Reward

Terminal only, evaluated once per trajectory on the final image against the teacher's image for
the same (noise, condition) pair:

| term | description | differentiable |
|---|---|:--:|
| `clip` | CLIP image-image cosine | yes |
| `dino` | DINOv3 patch-token cosine (dense/structural agreement) | yes |
| `perception` | Meta Perception Encoder cosine | yes |
| `lpips` | negative LPIPS perceptual distance | yes |
| `mse` | negative pixel MSE | yes |
| `kl` | negative forward KL over intensity histograms | (trivially) |
| `jpeg` | negative JPEG-encoded size (preference term) | **no** |
| `sharpness` | counting-based edge-width score (preference term) | **no** |
| `text_image` | CLIP alignment to the class name / caption (teacher-free) | via argmax: no |
| `aesthetic` | LAION aesthetic score (uint8 input) | **no** |

The two paper configurations are `--reward_fn clip` (R₁) and
`--reward_fn clip+dino+perception+lpips` (R₂, equal weights). Terms are combined with `+` and
optionally weighted with `--reward_weights`. They live on very different scales (cosine ~0.8,
`-MSE` ~-0.01, `-LPIPS` ~-0.5), so an unweighted sum lets one term dominate; per-term values are
logged separately so this is visible.

The non-differentiable rows are the point of the RL formulation: a direct-backprop method
receives an exactly zero gradient from them. `jpeg` and `sharpness` are the preference terms of
the paper's preference experiment, added as `R + gamma * R_pref` with nothing else changed.

### Advantage baseline

The paper's runs use **batch standardisation** (DDPO-style), which is the default:

```
A_hat = clip( (R - mean_B) / (std_B + eps), -A_max, A_max ),   A_max = 5
```

Rollouts are **not** grouped by conditioning and no group-relative advantage is used. Since the
batch mixes conditionings, a group-relative baseline would remove the difficulty of the batch
rather than of one conditioning, and what makes a shared baseline reasonable here is that every
rollout is scored against its own teacher reference.

A group-relative option (`--group_size k>1`) and a per-key running mean are implemented and
selectable, but no reported number uses them. If you enable `--group_size k>1`, note that
`--adv_normalize group_std` rescales every group to unit variance including degenerate ones where
all rollouts scored within 1e-4 of each other, turning noise into full-strength gradient;
`global_std` divides by the epoch-wide std instead so uninformative groups stay small.

### Why LoRA

Beyond memory. The alignment of a score-function gradient with the true gradient scales like
`sqrt(n_samples / n_params)`; with ~10^2 samples per epoch and 3x10^8 parameters that ratio is
~10^-3, i.e. essentially noise, and Adam takes a step of size `lr` regardless. Shrinking the
trainable set raises the signal-to-noise ratio, and zero-initialised `B` makes the adapter an
implicit trust region. Empirically the LoRA student's FID is unchanged across clip ranges while a
full-parameter student's moves by more than seven FID points between the same two settings.

---

## Diagnostics

Policy-gradient training on diffusion models fails quietly: the reward curve of a run that
converged and one that never moved look similar. Every run therefore logs the following to
`log.jsonl`, one line per epoch.

| field | what it tells you |
|---|---|
| `ratio_t0` | Importance ratio at the **first** minibatch of the **first** inner epoch, before any optimizer step. Must be `1.000000`. Anything else means the recomputed log-prob comes from a different network than the rollout used. The epoch-mean `ratio` cannot show this, since it mixes in genuine post-update drift. |
| `lora_drift` / `param_drift` | Relative weight change since init. Distinguishes "converged" from "never left the initialisation" — the reward curve cannot. |
| `reward_std` | Spread of reward across the batch. If it is ~0, the exploration noise produces no measurable reward difference and there is nothing to learn; raise `--eta`. |
| `eval_reward` | Deterministic (`eta=0`) reward on held-out pairs. Training reward is measured under exploration noise and is far too noisy to select checkpoints on. |
| `clipfrac` | Fraction of samples outside the clip range. Exactly 0 means the clipped surrogate is inert and the update is plain REINFORCE. |
| `opt_steps` | Optimizer steps per epoch. Easy to be off by 10x without noticing. The paper's ImageNet runs take 400 (100 iterations x 4 inner epochs). |
| `nfe_cum`, `pflops_cum` | Cumulative compute (see below). |
| `unique_pairs` | Distinct conditions seen this epoch. |

`reward_curve.pdf`, `loss_curve.pdf` and `drift_curve.pdf` are rewritten every epoch, so a killed
run still leaves usable figures.

**The training reward is not a stopping signal.** It keeps rising after sample quality has
plateaued; past the fixed budget, samples acquire artefacts the reward does not penalise. The
training length is fixed once per branch from held-out FID and then held constant. On the SD
branch the semantic rewards peak between epochs 12 and 17 of a 20-epoch run and over-optimise
after that; a smaller search space delays the onset, which is why ImageNet-64 tolerates a longer
budget.

---

## Compute accounting

Both branches track training FLOPs. The per-forward cost is measured once at startup with fvcore;
the training loop only increments integer counters, so there is no measurable effect on
throughput. Written to `flops.json` every epoch.

Conventions, stated because they are where papers silently disagree:

* FLOPs = 2 x MACs.
* Backward is charged 2x the forward (standard approximation, not measured).
* Counts are per **image**, so they do not change with batch size.
* NFE counts diffusion-network calls only. **With classifier-free guidance every sampler step is
  two UNet calls**; that factor is included. An NFE number reported without saying whether CFG is
  included is off by 2x.
* Reward encoders and the VAE decoder are counted separately — not part of anyone's NFE budget,
  but not free either.

The teacher pool dominates the total on both branches (`num_pairs x (2 x teacher_steps - 1)` on
EDM), so the marginal cost of an objective is the more informative quantity and is reported
separately. Training without real images is what makes the pool necessary: a consistency or
progressive target starts from a point on the teacher's trajectory, and with no dataset the only
way to obtain one is to run the teacher.

> **Check before quoting a number.** The SD branch as shipped re-runs the teacher's 50-step CFG
> rollout per epoch rather than reading a stored pool. If you report SD-branch FLOPs, state which
> of the two you ran; the two accountings differ by the epoch count.

---

## Reproducibility mechanics

**Run directories are versioned.** Re-running the same configuration writes to `<dir>_run2`,
`_run3`, ... instead of appending into the previous run's `log.jsonl` and overwriting its
`best.pt`. Since the epoch counter restarts at 0, a merged log cannot be separated afterwards.
Disabled when resuming (`--resume_from`), where continuing in place is correct.

**Every run writes `config.json`** with the complete argument set. Two runs that behaved
differently are diagnosed by diffing those files, not by reading code:

```bash
diff <(python -m json.tool logs/<old>/config.json) <(python -m json.tool logs/<new>/config.json)
```

**Evaluation results are cached and keyed by protocol.** `metrics_<ckpt>_<protocol>.json` plus an
append-only `eval_log.jsonl` and a human-readable `eval_results.txt`, all next to the checkpoint.
Re-evaluating an already-measured (checkpoint, dataset, split, n, steps) combination loads from
disk; `--force` recomputes. Each record carries the full protocol so a number is interpretable
months later.

**The teacher pool is protected.** If an existing pool belongs to a different set
(`pool_seed`, `num_pairs`), the new one is written to a suffixed filename rather than replacing
hours of teacher sampling. `--overwrite_cache 1` forces.

---

## Evaluation

```bash
python scripts/eval_imagenet_edm.py --student_ckpt <ckpt> --edm_repo <edm> \
    --real_dir <imagenet_val_64> --num_real 10000
```

The paper's protocol is 10,000 generated samples against 10,000 real ImageNet-64 validation
images, and 5,000 MS-COCO validation prompts on the SD branch, with `eta = 0` and identical seeds
across compared methods. Absolute FID under this protocol is higher than published numbers
measured with 50k samples, so values are comparable only within one table.

Reports:

* **FID** for the student *and* the teacher against the same reference, plus **`FID_gap`**. The
  gap isolates what distillation cost, as opposed to what the teacher is worth.
* **PRDC** (precision / recall / density / coverage) on DINOv3 features. FID alone hides mode
  collapse, which is the failure mode RL fine-tuning is most prone to. If reward rises while
  recall falls, that is reward hacking, not progress. Recall and Coverage are treated as primary
  alongside FID for this reason.
* **`class_acc`** — top-1 agreement of a pretrained classifier with the conditioning label
  (EDM branch).
* **`paired_*`** — the training reward terms, measured on the evaluation set.

Two protocol details that quietly change FID: real images are shuffled with a fixed seed before
subsampling (a recursive glob over ImageNet returns class-sorted paths, so taking the first N
gives a handful of classes), and downsampling uses a **box** filter to match the standard
downsampled-ImageNet-64 protocol the teacher was trained on. Both are recorded in the metrics
file.

Use `--source fresh` for held-out (noise, class) pairs; the default `cache` reuses the training
pool, which measures fit rather than generalisation and says so in the output.

---

## Known issues and gotchas

These are documented in-code where they occur. Listed here because each cost real debugging time.

**EDM is not compatible with `torch.autocast`.** `EDMPrecond.forward` ends with
`assert F_x.dtype == dtype`, decided by the network's own `use_fp16` flag. Under autocast the
inner model returns bf16 while the precond expects fp32 and the assertion fires. EDM ships its
own mixed precision (`weight.to(x.dtype)` per layer); use `--teacher_fp16` / `--student_fp16`.

**The EDM ImageNet-64 checkpoint was trained with dropout=0.10.** The student must stay in
`eval()` mode during the PPO update. `train()` recomputes log-probs through a dropout-perturbed
network, so the importance ratio is biased rather than 1 and the update optimises a network that
neither the rollout nor the evaluation uses. SD's UNet has no dropout, which is why this only
affects the EDM branch. `requires_grad` is what controls gradient flow, not the training flag.

**Reseeding the global RNG for the sample grid silently collapses training.** The eval grid uses
a fixed seed for comparability; the RNG state must be saved and restored around it, or the next
epoch's rollout replays the same pool indices and the same exploration noise.

**Per-step gradient magnitude is wildly unequal.** The log-prob gradient at step `t` scales like
`1/sigma_up[t]`, and `sigma_up` spans ~20 down to ~0.001 over a Karras schedule — a ~10^4 ratio.
Unweighted, the last steps consume the entire gradient-norm budget and the early steps never
train. `--step_weighting sigma` equalises this.

**`eta` is not just a sharpness knob.** `eta=1` drives `sigma_down` to ~0, so each step discards
the deterministic ODE direction entirely ("denoise fully, then renoise") and the sampler
converges toward the posterior mean, which is blurry and structurally unstable at few steps.
0.2–0.5 keeps the trajectory near the ODE path while leaving enough exploration for the policy
gradient. On latent models the VAE decoder hides most of this, so inspect the latent-space effect
rather than the decoded image.

**`latent_kl` in the SD branch contributes no gradient.** It is computed inside the no-grad
rollout, so `kl_coef` scales a constant. `kl0.0` and `kl1.0` runs are the same experiment. This
is why the reported SD runs use `beta = 0`. The DRaFT arm computes it with a gradient, so set
`kl_coef = 0` there to match.

**Guidance consistency of the importance ratio.** The PPO ratio assumes actions are drawn from
the distribution whose log-density the update evaluates. The SD rollout samples with
classifier-free guidance; if the update recomputes log-probs from the conditional branch alone the
ratio sits systematically below 1, which under the clipped surrogate zeroes the gradient for
negative-advantage samples while keeping it for positive ones — reward-weighted regression rather
than PPO. The reported runs use the guided composition in **both** rollout and update
(`config.train.cfg = True`), which doubles the network evaluations per transition. Both variants
are selectable and `ratio_t0` measures the discrepancy directly.

**The SD reward is computed on washed-out pixels.** `pipeline_with_logprob` applies
`clamp(0,1)` to the VAE output and then hands it to `image_processor.postprocess`, which
denormalises assuming a [-1,1] input. Composed, the decoder's range is mapped into **[0.5, 1]**.
The qualitative eval (standard `__call__`) is unaffected, so training and inspection disagree.
`train_draft_coco.py` replicates this by default (`--match_pipeline_decode`) so the arms stay
comparable; removing the `clamp(0,1)` line fixes both at once.

---

## Citation

```bibtex
@inproceedings{redif2027,
  title     = {ReDiF: Resource-Efficient Few-Step Diffusion Distillation via
               Reinforcement Learning},
  author    = {Anonymous},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  note      = {Under review}
}
```

Built on [ddpo-pytorch](https://github.com/kvablack/ddpo-pytorch) (Black et al., DDPO),
[NVlabs/edm](https://github.com/NVlabs/edm) (Karras et al., 2022) and
[diffusers](https://github.com/huggingface/diffusers).
