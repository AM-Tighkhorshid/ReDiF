"""
ddpo_pytorch/rewards_pref.py - reward registry for the PREFERENCE experiments.

A superset of ddpo_pytorch/rewards.py (every reward there is also here, with the
same names and behaviour) plus the non-differentiable preference rewards. It is
a separate file so the original rewards.py and the scripts that use it are left
untouched.

Unified call signature for every reward function returned by `get_reward_fn`:

    fn(student_images, teacher_images, prompts) -> (scores: list[float], info: dict | None)

`student_images` / `teacher_images` are (B, C, H, W) float tensors in [0, 1]
(or lists of PIL images); `prompts` is the list[str] of text prompts used to
condition both models for that batch.

Reward types
------------
"clip"        - CLIP image-image cosine similarity (student <-> teacher).
                This is the reward described in the ReDiF paper; the actual
                implementation lives in `ddpo_pytorch/clip_distill.py`.
"dino"        - DINOv3 patch-token cosine similarity (student <-> teacher).
                Backed by timm's `vit_base_patch16_dinov3.lvd1689m` checkpoint.
"perception"  - Meta Perception Encoder (PE) image-image cosine similarity
                (student <-> teacher). NOTE: "Perception Encoder" is NOT the
                same model family as LPIPS (see the "lpips" vs "perception"
                note below) - PE is a large-scale CLIP-style contrastive
                vision(-language) encoder (arXiv:2504.13181, Meta, Apr 2025),
                loaded here via timm's `vit_pe_core_base_patch16_224.fb`
                checkpoint. It measures similarity in a general-purpose
                semantic embedding space, not a human-perceptual-similarity-
                calibrated one.
"lpips"       - negative LPIPS perceptual distance (student <-> teacher).
                This is the metric that was previously (mis-)labeled
                "perception" in this file - LPIPS ("Learned Perceptual Image
                Patch Similarity") is a distance calibrated to match human
                judgments of patch similarity using a fixed, frozen backbone
                (VGG here), which is a different model family and a
                different training objective from Perception Encoder above.
                Kept as its own reward type since the two capture different
                notions of "similarity" and are not interchangeable.
"text_image"  - CLIP image-text alignment (student image <-> prompt).
"aesthetic"   - LAION aesthetic score (student image only).
"mse"         - negative pixel-space MSE (student <-> teacher):
                    reward = -MSE(student_pixels, teacher_pixels)
                A less-negative (higher) reward means the student image is
                closer to the teacher image in pixel space.
"kl"          - negative KL divergence between per-channel pixel-intensity
                histograms of the student and teacher images:
                    reward = -KL(P_teacher || P_student)
                See `kl_divergence_reward_fn` docstring for the exact
                histogram construction, bin count, and why the *forward* KL
                (teacher as reference distribution) is used here rather than
                the reverse KL.

Preference rewards (non-differentiable by construction)
-------------------------------------------------------
The rewards above all measure agreement with the teacher, so their optimum IS
the teacher. The group below does something different: it injects a preference
the teacher does not have. Each is built on a counting operation - an
indicator, a threshold, a set cardinality - whose gradient is zero almost
everywhere. That is deliberate. They are not rewards we chose not to
differentiate; they are rewards that cannot be differentiated, and they exist
to support the claim that a terminal reward optimized by policy gradients can
carry objectives no per-step supervised target and no pathwise gradient can
express.

"hue_band"      - fraction of colourful, non-dark pixels whose hue falls in a
                  target band. Shifts the palette.
"edge_density"  - -|edge_fraction - target|. Pushes toward more or less fine
                  detail.
"palette_count" - -|distinct quantized colours - target|. Produces a flat,
                  posterized look.
"jpeg"          - negative JPEG-encoded size in kilobytes, i.e. the
                  compressibility reward from DDPO (Black et al. 2023). The
                  encoder is an entire discrete pipeline - 8x8 DCT, integer
                  quantization tables, run-length and Huffman coding - and its
                  output is a byte count. Nothing about it is differentiable,
                  and unlike the three above there is no natural soft
                  relaxation, which makes it the strongest of the four for the
                  claim. Pushes toward flat, low-detail, few-edge images.
"jpeg_target"   - -|kb - target|, for when you want a specific complexity
                  rather than the minimum.
"warm" / "cool" - (warm_frac - cool_frac) resp. its negative, where each
                  frac is the share of ALL pixels that are colourful (s>=0.25,
                  v>=0.15) and fall in the warm (330-70 deg) or cool (170-260 deg)
                  hue band. Hard hue/saturation indicators.
"sharpness"     - share of edge pixels whose transition is <= ~2 px wide
                  (neighbour-diff / local 5x5 range >= tau), times an
                  edge-presence factor. Contrast-invariant; thresholds only.
"cartoon"       - mean of (top-12 quantized-colour coverage, flat-pixel share,
                  sharpness). Counting + sorting + thresholds.
"cartoon_clip"  - share of CLIP zero-shot HARD votes (argmax, not softmax) for
                  "cartoon" over "photo" across 8 text pairs x 3 crops (+ one
                  prompt-conditioned pair). Semantic, far harder to game.
"vivid"         - share of strongly saturated, non-dark pixels.
"hue_band_soft" - a DIFFERENTIABLE stand-in for "hue_band", and the only
                  reward in this file not wrapped in `torch.no_grad()`. It is
                  the control arm and nothing else: run it with direct reward
                  backpropagation to show the soft version CAN be optimized
                  that way, then run "hue_band" to show the hard version
                  cannot move at all. Without that pair, "non-differentiable"
                  is an adjective rather than a measurement. Do not use it for
                  the PPO rows - the whole point is that PPO does not need it.

These names accept colon-separated arguments, so a beta sweep needs no code
edit:

    config.reward_types = ["clip", "hue_band:0:60:1.0"]      # warm, weight 1.0
    config.reward_types = ["clip", "hue_band:180:240:0.5"]   # cool,  weight 0.5
    config.reward_types = ["clip", "edge_density:0.05:1.0"]  # smoother
    config.reward_types = ["clip", "palette_count:8:1.0"]
    config.reward_types = ["clip", "warm:0.1"]                # style prefs: weight first
    config.reward_types = ["clip:0.5", "dino:0.5", "jpeg:0.2"] # base rewards take a weight too
    config.reward_types = ["sharpness:-0.5"]                   # negative weight = prefer blur

The trailing number is the weight applied to that term before the composite
sum, i.e. beta in R = S_CLIP + beta * R_pref.

EXPECT REWARD HACKING from this group. The cheapest way to maximize the
fraction of warm pixels is to make the entire image orange. Sweep beta rather
than picking one value, and report the trade-off against FID and teacher
similarity rather than the preference metric alone.

Notes on why every encoder call below is wrapped in `torch.no_grad()`
----------------------------------------------------------------------
In DDPO-style PPO, the reward is a black-box scalar, not a differentiable
term in the loss. The student is updated purely through the policy-gradient
term (importance ratio x advantage), computed from
`log_prob(next_latent | latent)` in the PPO training loop - never by
back-propagating through a reward model. Every reward encoder here (CLIP,
DINOv3, Perception Encoder, LPIPS, the aesthetic scorer) is loaded frozen and
run under `torch.no_grad()` for that reason. If you ever want a
*differentiable* distillation term (e.g. an auxiliary feature-matching loss
added directly to the PPO loss instead of used as a reward), that must be
implemented separately in the training script with the encoder's gradients
allowed to flow into the student's log-prob term's inputs - it should NOT be
bolted onto these reward functions.

The single exception is `hue_band_soft`, described above, which exists only so
that a direct-backpropagation baseline has something it can differentiate.
"""

import os
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor
from transformers import CLIPModel, CLIPProcessor

from ddpo_pytorch.clip_distill import clip_distillation_reward_fn

ImageBatch = Union[Sequence[Image.Image], torch.Tensor]
RewardFn = "callable[[ImageBatch, ImageBatch, Optional[List[str]]], Tuple[List[float], Optional[dict]]]"


# ---------------------------------------------------------------------------
# Shared image-preprocessing helpers
# ---------------------------------------------------------------------------

def _pil_or_tensor_to_tensor(images, size: int, mean, std, device) -> torch.Tensor:
    """
    Accept a list[PIL.Image] or a (B,C,H,W) float tensor in [0,1] or [0,255].
    Returns a (B,C,size,size) float32 tensor on `device`, normalized with the
    supplied mean/std.
    """
    transform = Compose(
        [
            Resize(size, interpolation=Image.BICUBIC),
            CenterCrop(size),
            ToTensor(),
            Normalize(mean=mean, std=std),
        ]
    )

    if isinstance(images, (list, tuple)) and isinstance(images[0], Image.Image):
        imgs = torch.stack([transform(img.convert("RGB")) for img in images])
        return imgs.to(device=device, dtype=torch.float32)

    if isinstance(images, torch.Tensor):
        imgs = images.to(device=device, dtype=torch.float32)
        if imgs.max() > 1.0 + 1e-3:  # [0,255] -> [0,1]
            imgs = imgs / 255.0
        if imgs.shape[2] != size or imgs.shape[3] != size:
            imgs = F.interpolate(imgs, size=(size, size), mode="bicubic", align_corners=False)
        mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)
        return (imgs - mean_t) / std_t

    raise TypeError(f"Images must be list[PIL.Image] or torch.Tensor, got {type(images)}")


def _to_float_tensor(images, device) -> torch.Tensor:
    """
    Convert images to a (B,C,H,W) float32 tensor in [0,1] on `device`,
    WITHOUT any normalization. Used for pixel-space MSE, the histogram-based
    KL reward, and every preference reward.
    """
    if isinstance(images, (list, tuple)) and isinstance(images[0], Image.Image):
        t = Compose([ToTensor()])
        imgs = torch.stack([t(img.convert("RGB")) for img in images])
        return imgs.to(device=device, dtype=torch.float32)

    if isinstance(images, torch.Tensor):
        imgs = images.to(device=device, dtype=torch.float32)
        if imgs.max() > 1.0 + 1e-3:
            imgs = imgs / 255.0
        return imgs

    raise TypeError(f"Images must be list[PIL.Image] or torch.Tensor, got {type(images)}")


def _to_float_tensor_keepgrad(images, device) -> torch.Tensor:
    """Like `_to_float_tensor`, but never detaches a tensor input.

    Only `hue_band_soft` uses this. `_to_float_tensor` calls `.to(dtype=...)`,
    which preserves the graph, but the [0,255] rescale branch compares
    `imgs.max()` against a threshold and that comparison forces a sync; more
    importantly a caller passing PIL images has already destroyed the graph.
    Keeping this separate makes the distinction explicit rather than implicit.
    """
    if not isinstance(images, torch.Tensor):
        raise TypeError(
            "hue_band_soft needs a tensor that still carries a graph; it was given "
            f"{type(images)}. Pass the VAE output directly, not PIL images."
        )
    return images.to(device=device, dtype=torch.float32)


# ---------------------------------------------------------------------------
# MSE reconstruction reward
# ---------------------------------------------------------------------------

def mse_reconstruction_reward_fn(teacher_pipeline, student_pipeline):
    """Negative pixel-space MSE between student and teacher output images."""
    device = student_pipeline.device

    def reward_fn(student_images, teacher_images, prompts=None):
        s = _to_float_tensor(student_images, device)
        t = _to_float_tensor(teacher_images, device)
        if s.shape != t.shape:
            t = F.interpolate(t, size=s.shape[2:], mode="bicubic", align_corners=False)

        with torch.no_grad():
            mse_per_sample = ((s - t) ** 2).mean(dim=[1, 2, 3])
            reward = -mse_per_sample

        info = {"mse": mse_per_sample.tolist(), "rmse": mse_per_sample.sqrt().tolist()}
        return reward.tolist(), info

    return reward_fn


# ---------------------------------------------------------------------------
# KL-divergence reconstruction reward
# ---------------------------------------------------------------------------

def _batched_channel_histogram(images: torch.Tensor, n_bins: int, value_range=(0.0, 1.0)) -> torch.Tensor:
    """
    Vectorized per-image, per-channel intensity histogram.

    images : (B, C, H, W) float tensor with values in `value_range`.
    Returns: (B, C, n_bins) tensor of raw (unnormalized) bin counts.

    Implemented with `scatter_add_` instead of a per-sample `torch.histc`
    loop - `torch.histc` only supports a single flat tensor per call (no
    batch dimension), so a Python-level loop over B*C histograms would be
    both slow and awkward to keep on-device across a whole rollout batch.
    """
    B, C, H, W = images.shape
    lo, hi = value_range
    bin_width = (hi - lo) / n_bins
    # clamp so a pixel exactly at `hi` still lands in the last bin instead of
    # overflowing to index n_bins
    clamped = images.clamp(lo, hi - 1e-6)
    bin_idx = ((clamped - lo) / bin_width).long().clamp(0, n_bins - 1)  # (B, C, H, W)
    bin_idx = bin_idx.reshape(B, C, H * W)

    counts = torch.zeros(B, C, n_bins, device=images.device, dtype=images.dtype)
    counts.scatter_add_(dim=2, index=bin_idx, src=torch.ones_like(bin_idx, dtype=images.dtype))
    return counts


def kl_divergence_reward_fn(teacher_pipeline, student_pipeline, n_bins: int = 32, eps: float = 1e-6):
    """
    Negative KL divergence between student and teacher images, estimated
    from per-channel pixel-intensity histograms:

        reward = -KL(P_teacher || P_student)
                = -sum_bins  P_teacher(bin) * log( P_teacher(bin) / P_student(bin) )

    This is deliberately the SAME kind of cheap, no-encoder, purely
    pixel-space signal as `mse_reconstruction_reward_fn` (as requested) - it
    does not load any extra network, it just compares the two images'
    intensity distributions directly. Two design choices worth being
    explicit about:

    1. Direction of the KL: this uses the *forward* KL, KL(teacher ||
       student), i.e. the teacher's histogram is the reference ("true")
       distribution and the student's is the approximation. This mirrors
       the usual distillation convention (student approximates teacher) and
       is mode-covering: it penalizes the student most heavily for having
       near-zero probability mass in an intensity bin the teacher image
       actually uses. The reverse KL(student || teacher) would instead most
       heavily penalize the student for putting mass somewhere the teacher
       doesn't - a different (mode-seeking) failure mode. Swap the two `_p`
       tensors in the `kl_per_channel` line below if you want that instead.
    2. Per-channel, not joint-RGB: histograms are computed independently
       per color channel and the resulting per-channel KLs are summed. This
       is a standard simplification (a full joint RGB histogram needs
       exponentially more bins to stay statistically meaningful at typical
       image resolutions) but it does mean this reward is blind to
       cross-channel correlation and, like MSE, completely blind to spatial
       structure - two images with identical per-channel intensity
       histograms but totally different content would score a KL of ~0.
       Use alongside "clip"/"dino"/"perception"/"lpips" if spatial/semantic
       structure matters for your use case, not as a spatial-structure
       reward on its own.

    `eps` is Laplace-style smoothing added to every bin before normalizing,
    so an empty student bin where the teacher has mass doesn't produce a
    +inf KL from a single outlier pixel.
    """
    device = student_pipeline.device

    def reward_fn(student_images, teacher_images, prompts=None):
        s = _to_float_tensor(student_images, device)
        t = _to_float_tensor(teacher_images, device)
        if s.shape != t.shape:
            t = F.interpolate(t, size=s.shape[2:], mode="bicubic", align_corners=False)

        with torch.no_grad():
            s_counts = _batched_channel_histogram(s, n_bins=n_bins)  # (B, C, n_bins)
            t_counts = _batched_channel_histogram(t, n_bins=n_bins)

            s_p = (s_counts + eps) / (s_counts.sum(dim=-1, keepdim=True) + eps * n_bins)
            t_p = (t_counts + eps) / (t_counts.sum(dim=-1, keepdim=True) + eps * n_bins)

            # KL(teacher || student), per (batch, channel), then summed over
            # channels - see docstring point 1 for the direction rationale.
            kl_per_channel = (t_p * (t_p.log() - s_p.log())).sum(dim=-1)  # (B, C)
            kl_per_sample = kl_per_channel.sum(dim=-1)  # (B,)
            reward = -kl_per_sample

        info = {"kl": kl_per_sample.tolist()}
        return reward.tolist(), info

    return reward_fn


# ---------------------------------------------------------------------------
# CLIP text-image alignment reward (student image <-> prompt)
# ---------------------------------------------------------------------------

def clip_text_image_alignment_reward_fn(student_pipeline):
    """Measures how well the STUDENT image matches the text prompt. Does not
    compare to the teacher; useful as an auxiliary signal alongside "clip"."""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else student_pipeline.device
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    model.requires_grad_(False)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    _MEAN = [0.48145466, 0.4578275, 0.40821073]
    _STD = [0.26862954, 0.26130258, 0.27577711]

    def encode_images(images):
        imgs = _pil_or_tensor_to_tensor(images, 224, _MEAN, _STD, device)
        with torch.no_grad():
            embeds = model.get_image_features(pixel_values=imgs)
        return F.normalize(embeds.float(), dim=-1)

    def encode_text(prompts):
        inputs = processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            embeds = model.get_text_features(**inputs)
        return F.normalize(embeds.float(), dim=-1)

    def reward_fn(student_images, teacher_images, prompts):
        if prompts is None:
            raise ValueError("prompts are required for text-image alignment reward")
        img_e = encode_images(student_images)
        text_e = encode_text(prompts)
        sims = (img_e * text_e).sum(dim=-1)
        return sims.tolist(), None

    return reward_fn


# ---------------------------------------------------------------------------
# DINOv3 image-image similarity reward
# ---------------------------------------------------------------------------

def dinov3_feature_extractor(device="cuda"):
    """Loads a DINOv3 ViT-B/16 via timm and returns an encode() closure.

    Requires a recent timm build with DINOv3 support
    (`pip install -U timm`). The registered name needs the pretrained-weight
    tag suffix - `vit_base_patch16_dinov3` alone is NOT a valid timm model
    name and will raise `RuntimeError: Unknown model`.
    """
    import timm

    # Other valid sizes (all need the `.lvd1689m` / `.sat493m` tag):
    #   vit_small_patch16_dinov3.lvd1689m
    #   vit_base_patch16_dinov3.lvd1689m
    #   vit_large_patch16_dinov3.lvd1689m / .sat493m
    #   vit_7b_patch16_dinov3.lvd1689m / .sat493m
    model_name = "vit_base_patch16_dinov3.lvd1689m"
    try:
        model = timm.create_model(model_name, pretrained=True).to(device)
    except RuntimeError as e:
        raise RuntimeError(
            f"Could not load '{model_name}' ({e}). DINOv3 entrypoints were "
            "only added to timm relatively recently - try `pip install -U timm`."
        ) from e
    model.eval()
    model.requires_grad_(False)

    # Number of non-patch tokens (CLS + register tokens, if any) prepended
    # to the patch-token sequence by timm's ViT implementation. We slice
    # these off so the reward reflects pure patch-level (local/dense)
    # similarity rather than mixing in the global CLS embedding.
    num_prefix_tokens = getattr(model, "num_prefix_tokens", 1)

    _MEAN = [0.485, 0.456, 0.406]
    _STD = [0.229, 0.224, 0.225]

    def encode(images):
        imgs = _pil_or_tensor_to_tensor(images, 512, _MEAN, _STD, device)
        with torch.no_grad():
            feats = model.forward_features(imgs)
            if isinstance(feats, dict):
                # HF-style wrapper (e.g. transformers Dinov3Model) - already
                # patch-tokens-only.
                feats = feats.get("x_norm_patchtokens", feats.get("x", feats))
            elif feats.dim() == 3 and num_prefix_tokens > 0:
                # Plain timm ViT: [CLS, (registers...), patch_tokens...]
                feats = feats[:, num_prefix_tokens:, :]
        return F.normalize(feats.float(), dim=-1)

    return encode


def dinov3_reward_fn(teacher_pipeline, student_pipeline):
    device = student_pipeline.device
    encode = dinov3_feature_extractor(device)

    def reward_fn(student_images, teacher_images, prompts=None):
        s_feats = encode(student_images)
        t_feats = encode(teacher_images)
        if s_feats.dim() == 3 and t_feats.dim() == 3:
            # [batch, num_patch_tokens, dim] -> per-token cosine sim, then
            # averaged over tokens for a single scalar per image.
            sims = F.cosine_similarity(s_feats, t_feats, dim=2).mean(dim=1)
        else:
            sims = F.cosine_similarity(s_feats, t_feats, dim=-1)
        return sims.tolist(), None

    def feature_fn(student_images, teacher_images):
        return encode(student_images), encode(teacher_images)

    reward_fn.feature_fn = feature_fn
    return reward_fn


# ---------------------------------------------------------------------------
# Perception Encoder (PE) image-image similarity reward
#
# NOT the same thing as LPIPS (see `lpips_reward_fn` below and the module
# docstring). Perception Encoder (Bolya et al., "Perception Encoder: The
# best visual embeddings are not at the output of the network",
# arXiv:2504.13181, Meta, Apr 2025) is a family of large-scale CLIP-style
# vision(-language) encoders trained with contrastive vision-language
# learning, released via https://github.com/facebookresearch/perception_models
# and integrated into timm (as of the `.fb`-suffixed `vit_pe_core_*`
# checkpoints, timm >= ~1.0.16). It produces general-purpose semantic image
# embeddings - closer in spirit to CLIP/DINO here than to LPIPS, which is a
# small, fixed backbone (VGG/AlexNet/SqueezeNet) *calibrated specifically to
# match human patch-similarity judgments* rather than trained for general
# semantic retrieval/classification.
# ---------------------------------------------------------------------------

def perception_encoder_feature_extractor(device="cuda", model_name="vit_pe_core_base_patch16_224.fb"):
    """Loads a Meta Perception Encoder (PE-Core) ViT via timm and returns an
    encode() closure producing a single global (pooled) embedding per image.

    Requires a recent timm build with PE support (`pip install -U timm`).
    Other available sizes/resolutions include:
        vit_pe_core_large_patch14_336.fb
        vit_pe_core_gigantic_patch14_448.fb
    """
    import timm
    from huggingface_hub import logout as _hf_logout

    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    os.environ.pop("HUGGINGFACE_HUB_TOKEN", None)

    try:
        _hf_logout()
    except Exception:
        pass

    try:
        # num_classes=0 drops the classifier head and returns the pooled
        # embedding directly from model(imgs) - the PE-Core analogue of
        # CLIP's `get_image_features`.
        model = timm.create_model(model_name, pretrained=True, num_classes=0).to(device)
    except RuntimeError as e:
        raise RuntimeError(
            f"Could not load '{model_name}' ({e}). Perception Encoder entrypoints "
            "were only added to timm relatively recently - try `pip install -U timm`."
        ) from e
    model.eval()
    model.requires_grad_(False)

    try:
        data_cfg = timm.data.resolve_data_config({}, model=model)
        mean = list(data_cfg.get("mean", (0.5, 0.5, 0.5)))
        std = list(data_cfg.get("std", (0.5, 0.5, 0.5)))
        size = data_cfg.get("input_size", (3, 224, 224))[-1]
    except Exception:
        # Fall back to PE-Core's documented normalization/resolution if
        # timm's own config resolution fails for some reason.
        mean, std, size = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], 224

    def encode(images):
        imgs = _pil_or_tensor_to_tensor(images, size, mean, std, device)
        with torch.no_grad():
            embeds = model(imgs)  # (B, embed_dim) - already globally pooled
        return F.normalize(embeds.float(), dim=-1)

    return encode


def perception_encoder_reward_fn(teacher_pipeline, student_pipeline):
    device = student_pipeline.device
    encode = perception_encoder_feature_extractor(device)

    def reward_fn(student_images, teacher_images, prompts=None):
        s_feats = encode(student_images)
        t_feats = encode(teacher_images)
        sims = F.cosine_similarity(s_feats, t_feats, dim=-1)
        return sims.tolist(), None

    def feature_fn(student_images, teacher_images):
        return encode(student_images), encode(teacher_images)

    reward_fn.feature_fn = feature_fn
    return reward_fn


# ---------------------------------------------------------------------------
# LPIPS perceptual-distance reward - lower LPIPS = better = higher reward
#
# This is the metric that lived under the name "perception" before; renamed
# to "lpips" to avoid clashing with the actual Perception Encoder reward
# above, since the two measure different things and neither is a substitute
# for the other (see module docstring).
# ---------------------------------------------------------------------------

def lpips_reward_fn(teacher_pipeline, student_pipeline):
    import lpips

    device = student_pipeline.device
    model = lpips.LPIPS(net="vgg").to(device).eval()
    model.requires_grad_(False)

    def _prep(images):
        if isinstance(images, (list, tuple)) and isinstance(images[0], Image.Image):
            t = Compose([Resize(224), CenterCrop(224), ToTensor()])
            imgs = torch.stack([t(img.convert("RGB")) for img in images])
        elif isinstance(images, torch.Tensor):
            imgs = images.float()
            if imgs.max() > 1.0 + 1e-3:
                imgs = imgs / 255.0
            if imgs.shape[2] != 224 or imgs.shape[3] != 224:
                imgs = F.interpolate(imgs, (224, 224), mode="bicubic", align_corners=False)
        else:
            raise TypeError(f"Unsupported image type: {type(images)}")
        return (imgs * 2.0 - 1.0).to(device=device, dtype=torch.float32)

    def reward_fn(student_images, teacher_images, prompts=None):
        s = _prep(student_images)
        t = _prep(teacher_images)
        with torch.no_grad():
            dists = model(s, t)
            # NOTE: use view(-1) instead of squeeze(). squeeze() collapses a
            # batch of size 1 down to a 0-d tensor, and `.tolist()` on a 0-d
            # tensor returns a bare float instead of a list, which breaks
            # any downstream code (e.g. composite_reward_fn below) expecting
            # one score per sample as a list.
            dists = dists.view(-1)
        return (-dists).tolist(), None

    def feature_fn(student_images, teacher_images):
        return _prep(student_images), _prep(teacher_images)

    reward_fn.feature_fn = feature_fn
    return reward_fn


# ---------------------------------------------------------------------------
# Aesthetic score reward (student image only, no teacher comparison)
# ---------------------------------------------------------------------------

def aesthetic_reward_fn(student_pipeline):
    from ddpo_pytorch.aesthetic_scorer import AestheticScorer

    device = student_pipeline.device
    scorer = AestheticScorer(dtype=torch.float32).to(device).eval()
    scorer.requires_grad_(False)

    def _prep(images):
        if isinstance(images, (list, tuple)) and isinstance(images[0], Image.Image):
            t = Compose([Resize(224), CenterCrop(224), ToTensor()])
            imgs = torch.stack([t(img.convert("RGB")) for img in images])
            return (imgs * 255).round().clamp(0, 255).to(torch.uint8).to(device)
        if isinstance(images, torch.Tensor):
            imgs = images.to(device)
            if imgs.dtype != torch.uint8:
                imgs = (imgs * 255).round().clamp(0, 255).to(torch.uint8)
            if imgs.shape[2] != 224 or imgs.shape[3] != 224:
                imgs_f = imgs.float() / 255.0
                imgs_f = F.interpolate(imgs_f, (224, 224), mode="bicubic", align_corners=False)
                imgs = (imgs_f * 255).round().clamp(0, 255).to(torch.uint8)
            return imgs
        raise TypeError(f"Unsupported image type: {type(images)}")

    def reward_fn(student_images, teacher_images, prompts=None):
        imgs = _prep(student_images)
        with torch.no_grad():
            scores = scorer(imgs)
        if isinstance(scores, torch.Tensor):
            return scores.tolist(), None
        return list(scores), None

    return reward_fn


# ===========================================================================
# Preference rewards: non-differentiable by construction
#
# Everything above measures agreement with the teacher, so its optimum is the
# teacher. The group below injects a preference the teacher does not have.
# Each is built on a counting operation whose gradient is zero almost
# everywhere; see the module docstring for why that is the point rather than
# an oversight.
# ===========================================================================

def rgb_to_hsv(img: torch.Tensor):
    """(B,3,H,W) in [0,1] -> (hue in [0,360), saturation in [0,1], value in [0,1])."""
    r, g, b = img[:, 0], img[:, 1], img[:, 2]
    mx, _ = img.max(dim=1)
    mn, _ = img.min(dim=1)
    d = mx - mn

    h = torch.zeros_like(mx)
    safe = d > 1e-8
    # piecewise hue: the branch is chosen by which channel is the maximum
    rmax = safe & (mx == r)
    gmax = safe & (mx == g) & ~rmax
    bmax = safe & (mx == b) & ~rmax & ~gmax
    h[rmax] = (60.0 * ((g - b)[rmax] / d[rmax])) % 360.0
    h[gmax] = 60.0 * ((b - r)[gmax] / d[gmax]) + 120.0
    h[bmax] = 60.0 * ((r - g)[bmax] / d[bmax]) + 240.0
    h = h % 360.0

    s = torch.where(mx > 1e-8, d / mx.clamp_min(1e-8), torch.zeros_like(mx))
    return h, s, mx


def _in_hue_band(h, lo, hi):
    """Membership in a hue band, handling the wrap at 360 (e.g. 330->30 for reds)."""
    lo, hi = lo % 360.0, hi % 360.0
    return (h >= lo) & (h <= hi) if lo <= hi else (h >= lo) | (h <= hi)


def hue_band_reward_fn(teacher_pipeline, student_pipeline,
                       lo=0.0, hi=60.0, weight=1.0, sat_min=0.20, val_min=0.15):
    """Fraction of colourful, non-dark pixels whose hue lies in [lo, hi].

    The saturation and value floors matter. Hue is undefined for grey and
    numerically unstable for very dark pixels, so without them a night scene
    scores essentially at random and the reward measures noise rather than
    colour. Pixels below either floor are excluded from both the numerator and
    the denominator rather than counted as misses: an image that is
    legitimately mostly grey should be neutral under this reward, not punished
    by it.

    Quote the floors alongside the metric if hue_frac appears in the paper.
    """
    device = student_pipeline.device

    def reward_fn(student_images, teacher_images=None, prompts=None):
        s = _to_float_tensor(student_images, device)
        with torch.no_grad():
            h, sat, val = rgb_to_hsv(s.clamp(0, 1))
            valid = (sat >= sat_min) & (val >= val_min)
            hit = _in_hue_band(h, lo, hi) & valid          # indicator: gradient is zero
            n_valid = valid.flatten(1).sum(dim=1).clamp_min(1)
            frac = hit.flatten(1).sum(dim=1).float() / n_valid.float()
            colourful = n_valid.float() / max(valid[0].numel(), 1)
        info = {"hue_frac": frac.tolist(), "colourful_frac": colourful.tolist(),
                "band": [lo, hi], "sat_min": sat_min, "val_min": val_min}
        return (weight * frac).tolist(), info

    return reward_fn


def hue_band_soft_reward_fn(teacher_pipeline, student_pipeline,
                            lo=0.0, hi=60.0, weight=1.0, sharpness=15.0,
                            sat_min=0.20, val_min=0.15):
    """DIFFERENTIABLE stand-in for `hue_band` - the control arm, and nothing else.

    Replaces the indicator with a Gaussian bump centred on the band and the
    hard saturation/value floors with sigmoids, and deliberately does NOT run
    under `torch.no_grad()`, so a pathwise gradient can flow back into the
    student. Returns a tensor rather than a list for the same reason.

    Use it only for the direct-backpropagation baseline. Running it under PPO
    would defeat the purpose: the claim is that PPO does not need a
    differentiable form of the preference, and demonstrating that requires the
    hard version on the PPO rows.
    """
    device = student_pipeline.device
    centre = ((lo + hi) / 2.0) % 360.0
    half = max((hi - lo) / 2.0, 1.0)

    def reward_fn(student_images, teacher_images=None, prompts=None):
        s = _to_float_tensor_keepgrad(student_images, device).clamp(0, 1)
        h, sat, val = rgb_to_hsv(s)
        dh = torch.remainder(h - centre + 180.0, 360.0) - 180.0    # signed circular distance
        member = torch.exp(-0.5 * (dh / half) ** 2 * (sharpness / 15.0))
        w = torch.sigmoid((sat - sat_min) * 20.0) * torch.sigmoid((val - val_min) * 20.0)
        frac = (member * w).flatten(1).sum(dim=1) / w.flatten(1).sum(dim=1).clamp_min(1e-6)
        return weight * frac, {"hue_frac_soft": frac.detach().tolist()}

    return reward_fn


def _edge_fraction(imgs_u8: np.ndarray):
    """Returns (fractions, backend). imgs_u8: (B,H,W) uint8 grayscale."""
    try:
        import cv2
        fr = [float((cv2.Canny(im, 100, 200) > 0).mean()) for im in imgs_u8]
        return fr, "canny"
    except Exception:                                              # noqa: BLE001
        # Thresholded gradient magnitude. Still a hard threshold, so still
        # non-differentiable, but it is NOT Canny - no non-maximum suppression
        # and no hysteresis - and the two give different absolute edge
        # fractions. The backend is reported in info so a figure caption can
        # say which produced it; do not mix runs from both in one plot.
        fr = []
        for im in imgs_u8:
            g = im.astype(np.float32) / 255.0
            gx = np.zeros_like(g)
            gy = np.zeros_like(g)
            gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
            gy[1:-1, :] = g[2:, :] - g[:-2, :]
            fr.append(float((np.sqrt(gx ** 2 + gy ** 2) > 0.20).mean()))
        return fr, "sobel_threshold"


def edge_density_reward_fn(teacher_pipeline, student_pipeline, target=0.10, weight=1.0):
    """-|edge_fraction - target|. A higher target pushes toward busier, more
    textured images; a lower one toward flatter, smoother ones."""
    device = student_pipeline.device

    def reward_fn(student_images, teacher_images=None, prompts=None):
        s = _to_float_tensor(student_images, device)
        with torch.no_grad():
            gray = (0.299 * s[:, 0] + 0.587 * s[:, 1] + 0.114 * s[:, 2]).clamp(0, 1)
            u8 = (gray * 255).round().to(torch.uint8).cpu().numpy()
        fr, backend = _edge_fraction(u8)
        fr = np.asarray(fr, dtype=np.float32)
        rew = -np.abs(fr - target) * weight
        return rew.tolist(), {"edge_fraction": fr.tolist(), "target": target,
                              "backend": backend}

    return reward_fn


def palette_count_reward_fn(teacher_pipeline, student_pipeline,
                            target_colors=8, weight=1.0, levels=16):
    """-|distinct quantized colours - target| / target.

    Colours are counted after quantizing each channel to `levels` bins, so the
    score is the cardinality of a set of integer triplets - about as
    non-differentiable as a reward gets. Normalised by target so the scale does
    not depend on how many colours were requested.

    Resolution-dependent: a 512x512 image has more opportunities to occupy
    distinct quantization bins than a 64x64 one, so do not compare raw
    n_colors across the ImageNet-64 and COCO branches.
    """
    device = student_pipeline.device

    def reward_fn(student_images, teacher_images=None, prompts=None):
        s = _to_float_tensor(student_images, device)
        with torch.no_grad():
            q = (s.clamp(0, 1) * (levels - 1)).round().to(torch.int64)        # (B,3,H,W)
            code = q[:, 0] * levels * levels + q[:, 1] * levels + q[:, 2]     # (B,H,W)
            counts = [int(torch.unique(c).numel()) for c in code]
        counts_a = np.asarray(counts, dtype=np.float32)
        rew = -np.abs(counts_a - target_colors) / max(target_colors, 1) * weight
        return rew.tolist(), {"n_colors": counts, "target": target_colors,
                              "levels": levels}

    return reward_fn


def _jpeg_kb(imgs_u8: "np.ndarray", quality: int = 95):
    """Encoded size in kilobytes for each image. imgs_u8: (B,H,W,3) uint8.

    The byte count IS the reward signal. There is no relaxation of it: a JPEG
    encoder quantizes DCT coefficients against fixed integer tables and then
    entropy-codes the result, so the output is a step function of the input
    with zero gradient between steps. That is why this reward is the cleanest
    demonstration in this file - for hue and edges one can at least imagine a
    soft surrogate, and for this one cannot.
    """
    import io
    from PIL import Image as _Image
    out = []
    for im in imgs_u8:
        buf = io.BytesIO()
        _Image.fromarray(im, mode="RGB").save(buf, format="JPEG", quality=quality)
        out.append(buf.tell() / 1024.0)
    return out


def jpeg_reward_fn(teacher_pipeline, student_pipeline, weight=1.0, quality=95,
                   scale_kb=100.0):
    """Negative JPEG size: reward = -weight * kb / scale_kb.

    Divided by `scale_kb` so that a weight near 1 is comparable to a CLIP
    cosine similarity (which lives in roughly [0.8, 0.95]). A 512x512 SD sample
    encodes to something on the order of 50-200 kB, so without the division a
    weight of 1 would swamp every other term in the composite and the run would
    optimize nothing but file size. Check the logged `jpeg_kb` on the first
    epoch and adjust `scale_kb` if your images sit far outside that range.
    """
    device = student_pipeline.device

    def reward_fn(student_images, teacher_images=None, prompts=None):
        s = _to_float_tensor(student_images, device)
        with torch.no_grad():
            u8 = (s.clamp(0, 1) * 255).round().to(torch.uint8)
            u8 = u8.permute(0, 2, 3, 1).cpu().numpy()        # (B,H,W,3)
        kb = np.asarray(_jpeg_kb(u8, quality), dtype=np.float32)
        rew = -weight * kb / max(scale_kb, 1e-6)
        return rew.tolist(), {"jpeg_kb": kb.tolist(), "quality": quality,
                              "scale_kb": scale_kb}

    return reward_fn


def jpeg_target_reward_fn(teacher_pipeline, student_pipeline, target_kb=40.0,
                          weight=1.0, quality=95, scale_kb=100.0):
    """-weight * |kb - target_kb| / scale_kb, for a specific complexity rather
    than the minimum. Useful when the monotone version collapses images to flat
    colour fields before the preference is visible as anything else."""
    device = student_pipeline.device

    def reward_fn(student_images, teacher_images=None, prompts=None):
        s = _to_float_tensor(student_images, device)
        with torch.no_grad():
            u8 = (s.clamp(0, 1) * 255).round().to(torch.uint8)
            u8 = u8.permute(0, 2, 3, 1).cpu().numpy()
        kb = np.asarray(_jpeg_kb(u8, quality), dtype=np.float32)
        rew = -weight * np.abs(kb - target_kb) / max(scale_kb, 1e-6)
        return rew.tolist(), {"jpeg_kb": kb.tolist(), "target_kb": target_kb,
                              "quality": quality}

    return reward_fn


# ===========================================================================
# Style-preference rewards (warm / cool / sharpness / cartoon / vivid)
#
# Same contract as the group above: every score is built from indicators,
# thresholds, hysteresis or argmax votes, so d(reward)/d(pixels) is zero almost
# everywhere. They exist to show that a PPO-optimised terminal reward can inject
# a preference that no pathwise gradient could carry.
#
# Every one of them takes `weight` as its FIRST argument, so a sweep reads
#     "warm:0.1"   "cool:0.25"   "sharpness:0.5"   "cartoon:1.0"
# and a negative weight inverts the preference ("sharpness:-0.5" = prefer blur).
# ===========================================================================

WARM_BANDS = ((330.0, 70.0),)        # reds -> oranges -> yellows (wraps at 360)
COOL_BANDS = ((170.0, 260.0),)       # cyans -> azures -> blues


def _band_hits(h, bands):
    hit = torch.zeros_like(h, dtype=torch.bool)
    for lo, hi in bands:
        hit |= _in_hue_band(h, lo, hi)
    return hit


def colour_temperature_stats(imgs01: torch.Tensor, sat_min=0.25, val_min=0.15):
    """Per image: fraction of ALL pixels that are warm-and-colourful, and the same
    for cool. The denominator is the full image rather than the colourful subset,
    so desaturating everything except a few warm pixels does NOT score 1 - the
    only way up is to make a large part of the image visibly warm."""
    h, sat, val = rgb_to_hsv(imgs01.clamp(0, 1))
    valid = (sat >= sat_min) & (val >= val_min)
    n = float(valid[0].numel())
    warm = (_band_hits(h, WARM_BANDS) & valid).flatten(1).sum(1).float() / n
    cool = (_band_hits(h, COOL_BANDS) & valid).flatten(1).sum(1).float() / n
    return warm, cool


def colour_temperature_reward_fn(teacher_pipeline, student_pipeline, weight=1.0,
                                 sign=+1.0, sat_min=0.25, val_min=0.15):
    """warm: reward = weight * (warm_frac - cool_frac)   in [-1, 1]
       cool: reward = weight * (cool_frac - warm_frac)

    Scoring the DIFFERENCE (rather than warm_frac alone) means the policy is
    also paid for removing the opposite temperature, so a sunset with a blue sky
    is pushed toward an orange sky instead of just gaining an orange object.
    Expected hacking: a global orange / blue colour cast. Sweep the weight."""
    device = student_pipeline.device

    def reward_fn(student_images, teacher_images=None, prompts=None):
        s = _to_float_tensor(student_images, device)
        with torch.no_grad():
            warm, cool = colour_temperature_stats(s, sat_min, val_min)
            score = sign * (warm - cool)
        return (weight * score).tolist(), {"warm_frac": warm.tolist(),
                                           "cool_frac": cool.tolist()}

    return reward_fn


def _gray(imgs01: torch.Tensor) -> torch.Tensor:
    return (0.299 * imgs01[:, 0] + 0.587 * imgs01[:, 1] + 0.114 * imgs01[:, 2]).clamp(0, 1)


def _max_neighbour_diff(g: torch.Tensor) -> torch.Tensor:
    """(B,H,W) -> largest absolute difference to any 4-neighbour, per pixel.
    For an ideal step edge this equals the step height; for a ramp of width w
    it is height / w - which is what makes it a sharpness probe."""
    p = F.pad(g[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
    c = p[:, 1:-1, 1:-1]
    d = torch.stack([(c - p[:, :-2, 1:-1]).abs(), (c - p[:, 2:, 1:-1]).abs(),
                     (c - p[:, 1:-1, :-2]).abs(), (c - p[:, 1:-1, 2:]).abs()])
    return d.max(dim=0).values


def _local_range(g: torch.Tensor, k: int = 5) -> torch.Tensor:
    x = g[:, None]
    mx = F.max_pool2d(x, k, stride=1, padding=k // 2)
    mn = -F.max_pool2d(-x, k, stride=1, padding=k // 2)
    return (mx - mn)[:, 0]


def edge_sharpness_stats(imgs01: torch.Tensor, tau=0.5, min_step=0.08,
                         min_range=0.15, min_edge_frac=0.01):
    """Contrast-invariant edge crispness.

    Edge pixels: the pixel sits on a visible transition (largest neighbour
    difference >= min_step) inside a 5x5 window whose intensity range is
    >= min_range. An edge pixel is SHARP when neighbour_diff / local_range >= tau,
    i.e. the whole transition happens within ~1/tau pixels. tau=0.5 -> edges
    no wider than 2 px count as sharp. Dividing by the local range makes the test
    about edge WIDTH, not contrast, so the policy cannot win just by adding contrast.

    presence = min(1, edge_frac / min_edge_frac) multiplies the score, so an
    empty, edgeless image cannot score 1 by having only one crisp edge.
    Expected hacking: halos / over-sharpening / grain. Pair with jpeg to counter.
    """
    g = _gray(imgs01.clamp(0, 1))
    nd = _max_neighbour_diff(g)
    rng = _local_range(g, 5)
    edge = (nd >= min_step) & (rng >= min_range)
    sharp = edge & (nd >= tau * rng)
    n_edge = edge.flatten(1).sum(1).float()
    sharp_frac = sharp.flatten(1).sum(1).float() / n_edge.clamp_min(1.0)
    edge_frac = n_edge / float(g[0].numel())
    presence = (edge_frac / min_edge_frac).clamp(max=1.0)
    return sharp_frac * presence, sharp_frac, edge_frac


def sharpness_reward_fn(teacher_pipeline, student_pipeline, weight=1.0, tau=0.5):
    """reward = weight * sharp_edge_fraction * presence   in [0, 1]."""
    device = student_pipeline.device

    def reward_fn(student_images, teacher_images=None, prompts=None):
        s = _to_float_tensor(student_images, device)
        with torch.no_grad():
            score, sharp_frac, edge_frac = edge_sharpness_stats(s, tau=tau)
        return (weight * score).tolist(), {"sharp_edge_frac": sharp_frac.tolist(),
                                           "edge_frac": edge_frac.tolist()}

    return reward_fn


def cartoon_stats(imgs01: torch.Tensor, levels=6, top_k=12, flat_thresh=0.03):
    """Hand-crafted, counting-based 'cartoon-ness' in [0, 1].

    A cartoon / cel-shaded / flat-illustration image is (a) made of few colours,
    (b) mostly flat regions, (c) separated by crisp edges. Each is measured by a
    counting operation:

      palette  = share of pixels covered by the top_k most common colours after
                 quantising each channel to `levels` bins (set cardinality + sort)
      flat     = share of pixels whose largest neighbour difference < flat_thresh
      crisp    = sharp-edge fraction from `edge_sharpness_stats` (with presence)

    score = presence * (palette + flat + crisp) / 3, with presence =
    min(1, edge_frac / 1%), so a blank single-colour canvas scores 0, not 2/3.
    Expected hacking: posterisation and flat backgrounds. For a semantic
    (harder to game) version see `cartoon_clip`.
    """
    s = imgs01.clamp(0, 1)
    q = (s * (levels - 1)).round().to(torch.int64)
    code = q[:, 0] * levels * levels + q[:, 1] * levels + q[:, 2]           # (B,H,W)
    n = float(code[0].numel())
    palette = []
    for c in code:
        counts = torch.bincount(c.flatten(), minlength=levels ** 3).float()
        palette.append(counts.topk(top_k).values.sum() / n)
    palette = torch.stack(palette)
    flat = (_max_neighbour_diff(_gray(s)) < flat_thresh).flatten(1).float().mean(1)
    with_presence, crisp, edge_frac = edge_sharpness_stats(s)
    presence = with_presence / crisp.clamp_min(1e-8)
    presence = torch.where(crisp > 0, presence, (edge_frac / 0.01).clamp(max=1.0))
    # presence multiplies the WHOLE score: without it a blank canvas (palette=1,
    # flat=1) outscores every real photo.
    return presence * (palette + flat + crisp) / 3.0, palette, flat, crisp


def cartoon_reward_fn(teacher_pipeline, student_pipeline, weight=1.0):
    device = student_pipeline.device

    def reward_fn(student_images, teacher_images=None, prompts=None):
        s = _to_float_tensor(student_images, device)
        with torch.no_grad():
            score, palette, flat, crisp = cartoon_stats(s)
        return (weight * score).tolist(), {"cartoon_palette": palette.tolist(),
                                           "cartoon_flat": flat.tolist(),
                                           "cartoon_crisp": crisp.tolist()}

    return reward_fn


CARTOON_VS_PHOTO = [
    ("a cartoon", "a photo"),
    ("a cartoon illustration", "a realistic photograph"),
    ("an animated movie still", "a still from a live-action movie"),
    ("a flat vector illustration", "a DSLR photograph"),
    ("a comic book drawing", "a camera photo"),
    ("anime style artwork", "a photorealistic image"),
    ("a children's book illustration", "a documentary photograph"),
    ("a cel-shaded drawing", "a high resolution photo"),
]


def cartoon_clip_reward_fn(teacher_pipeline, student_pipeline, weight=1.0,
                           use_prompt=True):
    """Semantic cartoon-ness by CLIP zero-shot HARD VOTES.

    For every (cartoon text, photo text) pair, and for three views of each image
    (full frame + two centre crops), one vote is cast: 1 if the image embedding is
    closer to the cartoon text, else 0. With use_prompt=True one more pair is added
    per image: "<prompt>, cartoon style" vs "<prompt>, photograph".
    reward = weight * (#cartoon votes / #votes).

    The softmax over CLIP logits WOULD be differentiable; the argmax vote is not -
    it is a step function of the image. This keeps the reward in the same class as
    the others while being far harder to game with low-level statistics than
    `cartoon`, because the votes come from a semantic model."""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else student_pipeline.device
    # from_pretrained randomly initialises the weights before loading them, which
    # draws from the GLOBAL torch RNG - and that RNG supplies the per-step DDIM
    # noise (eta > 0) of every rollout. fork_rng makes loading this preference
    # model invisible to training, so "clip" and "clip + cartoon_clip" runs see
    # identical rollout noise until their weights diverge.
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    model.requires_grad_(False)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    _MEAN = [0.48145466, 0.4578275, 0.40821073]
    _STD = [0.26862954, 0.26130258, 0.27577711]

    def _text(texts):
        inp = processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            return F.normalize(model.get_text_features(**inp).float(), dim=-1)

    cartoon_t = _text([a for a, _ in CARTOON_VS_PHOTO])
    photo_t = _text([b for _, b in CARTOON_VS_PHOTO])

    def _views(s01):
        H, W = s01.shape[-2:]
        views = [s01]
        for frac in (0.8, 0.6):
            h, w = int(H * frac), int(W * frac)
            top, left = (H - h) // 2, (W - w) // 2
            views.append(s01[..., top:top + h, left:left + w])
        return views

    def reward_fn(student_images, teacher_images=None, prompts=None):
        s = _to_float_tensor(student_images, device).clamp(0, 1)
        votes, total = torch.zeros(s.shape[0], device=device), 0
        with torch.no_grad():
            for v in _views(s):
                x = _pil_or_tensor_to_tensor(v, 224, _MEAN, _STD, device)
                e = F.normalize(model.get_image_features(pixel_values=x).float(), dim=-1)
                votes += ((e @ cartoon_t.T) > (e @ photo_t.T)).float().sum(1)
                total += len(CARTOON_VS_PHOTO)
                if use_prompt and prompts is not None:
                    pc = _text([f"{p}, cartoon style" for p in prompts])
                    pp = _text([f"{p}, photograph" for p in prompts])
                    votes += ((e * pc).sum(-1) > (e * pp).sum(-1)).float()
                    total += 1
            frac = votes / total
        return (weight * frac).tolist(), {"cartoon_vote_frac": frac.tolist()}

    return reward_fn


def vivid_reward_fn(teacher_pipeline, student_pipeline, weight=1.0, sat_min=0.5, val_min=0.25):
    """Fraction of pixels that are strongly saturated and not dark. Pushes toward a
    vivid, poster-like palette; negative weight -> muted / desaturated look."""
    device = student_pipeline.device

    def reward_fn(student_images, teacher_images=None, prompts=None):
        s = _to_float_tensor(student_images, device)
        with torch.no_grad():
            _, sat, val = rgb_to_hsv(s.clamp(0, 1))
            frac = ((sat >= sat_min) & (val >= val_min)).flatten(1).float().mean(1)
        return (weight * frac).tolist(), {"vivid_frac": frac.tolist()}

    return reward_fn


# ---------------------------------------------------------------------------
# Composite reward (the single entry-point used by the training script)
# ---------------------------------------------------------------------------

_REWARD_BUILDERS = {
    "clip": lambda teacher_pipeline, student_pipeline: clip_distillation_reward_fn(
        teacher_pipeline, student_pipeline
    ),
    "dino": lambda teacher_pipeline, student_pipeline: dinov3_reward_fn(
        teacher_pipeline, student_pipeline
    ),
    "perception": lambda teacher_pipeline, student_pipeline: perception_encoder_reward_fn(
        teacher_pipeline, student_pipeline
    ),
    "lpips": lambda teacher_pipeline, student_pipeline: lpips_reward_fn(
        teacher_pipeline, student_pipeline
    ),
    "text_image": lambda teacher_pipeline, student_pipeline: clip_text_image_alignment_reward_fn(
        student_pipeline
    ),
    "aesthetic": lambda teacher_pipeline, student_pipeline: aesthetic_reward_fn(student_pipeline),
    "mse": lambda teacher_pipeline, student_pipeline: mse_reconstruction_reward_fn(
        teacher_pipeline, student_pipeline
    ),
    "kl": lambda teacher_pipeline, student_pipeline: kl_divergence_reward_fn(
        teacher_pipeline, student_pipeline
    ),
}

# Preference rewards take arguments, so they are registered separately with the
# names of their positional arguments in order. A reward_type of
# "hue_band:0:60:1.0" is parsed into hue_band_reward_fn(lo=0., hi=60., weight=1.).
_PREFERENCE_BUILDERS = {
    "hue_band":      (hue_band_reward_fn,      ["lo", "hi", "weight"]),
    "hue_band_soft": (hue_band_soft_reward_fn, ["lo", "hi", "weight"]),
    "edge_density":  (edge_density_reward_fn,  ["target", "weight"]),
    "palette_count": (palette_count_reward_fn, ["target_colors", "weight"]),
    "jpeg":          (jpeg_reward_fn,          ["weight", "quality"]),
    "jpeg_target":   (jpeg_target_reward_fn,   ["target_kb", "weight"]),
}


def _warm_builder(teacher_pipeline, student_pipeline, weight=1.0, sat_min=0.25):
    return colour_temperature_reward_fn(teacher_pipeline, student_pipeline, weight, +1.0, sat_min)


def _cool_builder(teacher_pipeline, student_pipeline, weight=1.0, sat_min=0.25):
    return colour_temperature_reward_fn(teacher_pipeline, student_pipeline, weight, -1.0, sat_min)


_PREFERENCE_BUILDERS.update({
    "warm":         (_warm_builder,          ["weight", "sat_min"]),
    "cool":         (_cool_builder,          ["weight", "sat_min"]),
    "sharpness":    (sharpness_reward_fn,    ["weight", "tau"]),
    "cartoon":      (cartoon_reward_fn,      ["weight"]),
    "cartoon_clip": (cartoon_clip_reward_fn, ["weight"]),
    "vivid":        (vivid_reward_fn,        ["weight", "sat_min"]),
})

# Rewards that never look at the teacher image. Everything else in
# _REWARD_BUILDERS compares student <-> teacher and so needs teacher images.
TEACHER_FREE_BASE_REWARDS = {"text_image", "aesthetic"}


def reward_needs_teacher(spec: str) -> bool:
    name = spec.split(":")[0]
    return name in _REWARD_BUILDERS and name not in TEACHER_FREE_BASE_REWARDS

_INT_ARGS = {"target_colors", "levels", "quality"}


def _weighted(fn, w: float):
    def weighted_fn(student_images, teacher_images, prompts=None):
        rew, info = fn(student_images, teacher_images, prompts)
        if isinstance(rew, torch.Tensor):
            return w * rew, info
        return [w * float(r) for r in rew], info

    for attr in ("feature_fn", "encode_images"):
        if hasattr(fn, attr):
            setattr(weighted_fn, attr, getattr(fn, attr))
    return weighted_fn


def parse_preference_spec(spec: str):
    """'hue_band:0:60:1.0' -> (builder, {'lo':0.0,'hi':60.0,'weight':1.0}), or None
    if `spec` does not name a preference reward."""
    name, *args = spec.split(":")
    if name not in _PREFERENCE_BUILDERS:
        return None
    builder, argnames = _PREFERENCE_BUILDERS[name]
    if len(args) > len(argnames):
        raise ValueError(
            f"'{spec}' passes {len(args)} arguments but '{name}' takes at most "
            f"{len(argnames)}: {argnames}.")
    kwargs = {}
    for k, v in zip(argnames, args):
        kwargs[k] = int(float(v)) if k in _INT_ARGS else float(v)
    return builder, kwargs


def get_reward_fn(reward_types: Union[str, List[str]], teacher_pipeline, student_pipeline):
    """
    Build a composite reward that sums all requested reward types.

    Reward names may carry colon-separated arguments for the preference
    rewards, e.g. "hue_band:0:60:1.0". The plain names behave exactly as
    before.

    Returns
    -------
    composite_reward_fn(student_images, teacher_images, prompts)
        -> (total: list[float], details: dict[str, list[float]])
    """
    if isinstance(reward_types, str):
        reward_types = [reward_types]
    if not reward_types:
        raise ValueError("reward_types must contain at least one reward name.")

    reward_fns = []
    for rtype in reward_types:
        base_name, *base_args = rtype.split(":")
        builder = _REWARD_BUILDERS.get(base_name)
        if builder is not None:
            # base rewards accept one optional argument: a weight ("clip:0.5")
            if len(base_args) > 1:
                raise ValueError(f"'{rtype}': base rewards take at most one argument (weight).")
            fn = builder(teacher_pipeline, student_pipeline)
            if base_args and float(base_args[0]) != 1.0:
                fn = _weighted(fn, float(base_args[0]))
            reward_fns.append(fn)
            continue

        spec = parse_preference_spec(rtype)
        if spec is None:
            known = sorted(_REWARD_BUILDERS) + [f"{k}[:args]"
                                                for k in sorted(_PREFERENCE_BUILDERS)]
            raise ValueError(f"Unknown reward_type: '{rtype}'. Choose from: {known}.")
        pref_builder, kwargs = spec
        reward_fns.append(pref_builder(teacher_pipeline, student_pipeline, **kwargs))

    # strip the ":args" suffix so log keys stay readable across a sweep; if the
    # same reward appears twice (e.g. two hue bands) disambiguate with an index.
    keys = []
    for rtype in reward_types:
        k = rtype.split(":")[0]
        keys.append(k if k not in keys else f"{k}_{len(keys)}")

    def composite_reward_fn(student_images, teacher_images, prompts=None):
        total_np = None
        details: Dict[str, List[float]] = {}
        for fn, key in zip(reward_fns, keys):
            rew, info = fn(student_images, teacher_images, prompts)
            rew_np = (
                rew.detach().cpu().float().numpy()
                if isinstance(rew, torch.Tensor)
                else np.array(rew, dtype=np.float32)
            )
            # weighted contribution of this term to the total
            details[key] = rew_np.tolist()
            # the raw, unweighted per-image measurements (jpeg_kb, warm_frac,
            # sharp_edge_frac, ...) - these are what a paper figure should plot,
            # because they do not change meaning when the weight is swept.
            for ik, iv in (info or {}).items():
                if ik != "band" and isinstance(iv, (list, tuple)) and len(iv) == len(rew_np) and \
                        all(isinstance(x, (int, float)) for x in iv):
                    details[f"{key}/{ik}"] = [float(x) for x in iv]
            total_np = rew_np if total_np is None else total_np + rew_np

        return total_np.tolist(), details

    composite_reward_fn.reward_fns = reward_fns
    composite_reward_fn.reward_types = reward_types
    return composite_reward_fn