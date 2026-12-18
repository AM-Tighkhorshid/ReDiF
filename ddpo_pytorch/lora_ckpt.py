"""
ddpo_pytorch/lora_ckpt.py - load a ReDiF `student_model/` directory WITH its LoRA.

Old train_ppo_coco.py runs saved the student with `save_pretrained()` on a
LoRA-patched UNet. The LoRA tensors ARE in the file, under keys like
    down_blocks.0.attentions.0.transformer_blocks.0.attn1.processor.to_q_lora.up.weight
but `StableDiffusionPipeline.from_pretrained()` (diffusers 0.17.1) silently drops
them, so you get the base model. This loader reads those tensors back and merges
them (W <- W + up @ down), which is exactly what the LoRA processor computes.

Works for both kinds of directory:
  * old checkpoints (LoRA keys present)       -> merged, prints how many
  * new, already-merged checkpoints / plain SD -> loaded unchanged

In evaluate.py replace
    pipe = StableDiffusionPipeline.from_pretrained(model_dir, torch_dtype=torch.float16, safety_checker=None)
with
    from ddpo_pytorch.lora_ckpt import load_sd_with_lora
    pipe = load_sd_with_lora(model_dir, torch_dtype=torch.float16)
"""

import os
import re

import torch
from diffusers import StableDiffusionPipeline

_LORA_KEY = re.compile(
    r"^(?P<attn>.+)\.processor\.(?P<proj>to_q|to_k|to_v|to_out)_lora\.(?P<ud>up|down)\.weight$")
_TARGET = {"to_q": "to_q", "to_k": "to_k", "to_v": "to_v", "to_out": "to_out.0"}


def _raw_unet_state(model_dir):
    d = os.path.join(model_dir, "unet")
    st = os.path.join(d, "diffusion_pytorch_model.safetensors")
    if os.path.exists(st):
        from safetensors.torch import load_file
        return load_file(st)
    bn = os.path.join(d, "diffusion_pytorch_model.bin")
    if os.path.exists(bn):
        return torch.load(bn, map_location="cpu")
    return {}


def lora_pairs_in_checkpoint(model_dir):
    pairs = {}
    for k, v in _raw_unet_state(model_dir).items():
        m = _LORA_KEY.match(k)
        if m:
            pairs.setdefault((m["attn"], m["proj"]), {})[m["ud"]] = v.float()
    return pairs


@torch.no_grad()
def load_sd_with_lora(model_dir, torch_dtype=torch.float32, network_alpha=None, verbose=True, **kwargs):
    kwargs.setdefault("safety_checker", None)
    pipe = StableDiffusionPipeline.from_pretrained(model_dir, torch_dtype=torch_dtype, **kwargs)
    pairs = lora_pairs_in_checkpoint(model_dir)
    for (attn, proj), ud in pairs.items():
        delta = ud["up"] @ ud["down"]
        if network_alpha is not None:
            delta *= network_alpha / ud["down"].shape[0]
        w = pipe.unet.get_submodule(f"{attn}.{_TARGET[proj]}").weight
        w.copy_((w.float() + delta).to(w.dtype))          # merge in fp32, then cast
    if verbose:
        msg = f"merged {len(pairs)} LoRA projections" if pairs else "no LoRA tensors (plain/merged checkpoint)"
        print(f"[load_sd_with_lora] {model_dir}: {msg}")
    return pipe
