import re
import os
import math
import warnings
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from peft import PeftModel
from peft.tuners.lora import LoraLayer, Linear
from peft.tuners.lora.bnb import Linear8bitLt

from .loss import BaLoRAKLLoss

logger = logging.getLogger(__name__)


# ── BaLoRA Forwards ──────────────────────────────────────────────────────────

def _broadcast_vad(vad_alpha: torch.Tensor, shape_input: torch.Size, device, dtype) -> torch.Tensor:
    diff = len(shape_input) - vad_alpha.ndim
    if diff > 0:
        vad_alpha = vad_alpha.view(*vad_alpha.shape, *([1] * diff))
    return vad_alpha.to(device=device, dtype=dtype)


def _set_vad_alpha(self, vad_alpha: torch.Tensor):
    self.vad_alpha = vad_alpha


def balora_linear_forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    if self.disable_adapters:
        if self.merged:
            self.unmerge()
        result = self.base_layer(x, *args, **kwargs)
    elif self.merged:
        result = self.base_layer(x, *args, **kwargs)
    else:
        result = self.base_layer(x, *args, **kwargs)
        torch_result_dtype = result.dtype
        for active_adapter in self.active_adapters:
            if active_adapter not in self.lora_A.keys():
                continue
            lora_A  = self.lora_A[active_adapter]
            lora_B  = self.lora_B[active_adapter]
            scaling = self.scaling[active_adapter]

            x = self._cast_input_dtype(x, lora_A.weight.dtype)
            h = lora_A(x)
            result = result + lora_B(h) * scaling

            if self.training:
                vad   = _broadcast_vad(self.vad_alpha, x.shape, x.device, x.dtype)
                h_sq  = F.linear(x.pow(2), lora_A.weight.pow(2))
                std_z = torch.sqrt(vad * h_sq + self.balora_tol)
                noise = lora_B(std_z * torch.randn_like(std_z))
                result = result + noise * scaling

        result = result.to(torch_result_dtype)
    return result


def balora_8bitlinear_forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    if self.disable_adapters:
        if self.merged:
            self.unmerge()
        result = self.base_layer(x, *args, **kwargs)
    elif self.merged:
        result = self.base_layer(x, *args, **kwargs)
    else:
        result = self.base_layer(x, *args, **kwargs)
        for active_adapter in self.active_adapters:
            if active_adapter not in self.lora_A.keys():
                continue
            lora_A  = self.lora_A[active_adapter]
            lora_B  = self.lora_B[active_adapter]
            scaling = self.scaling[active_adapter]

            requires_conversion = not torch.is_autocast_enabled()
            if requires_conversion:
                expected_dtype = result.dtype
                x = self._cast_input_dtype(x, lora_A.weight.dtype)

            h = lora_A(x)
            output = lora_B(h) * scaling
            if requires_conversion:
                output = output.to(expected_dtype)
            result = result + output

            if self.training:
                vad   = _broadcast_vad(self.vad_alpha, x.shape, x.device, x.dtype)
                h_sq  = F.linear(x.pow(2), lora_A.weight.pow(2))
                std_z = torch.sqrt(vad * h_sq + self.balora_tol)
                noise = lora_B(std_z * torch.randn_like(std_z))
                output = noise * scaling
                if requires_conversion:
                    output = output.to(expected_dtype)
                result = result + output
    return result

def _balora_save_pretrained(self, save_directory: str, posterior_model: nn.Module, **kwargs):
    """
    Saves LoRA adapter (via PEFT's default) + posterior_model checkpoint.

    Saves:
        {save_directory}/
            adapter_config.json        ← PEFT standard
            adapter_model.safetensors  ← PEFT standard
            posterior_model.pt         ← BaLoRA encoder
    """
    os.makedirs(save_directory, exist_ok=True)

    # Standard PEFT save
    PeftModel.save_pretrained(self, save_directory, **kwargs)

    # Save posterior model
    posterior_path = os.path.join(save_directory, "posterior_model.pt")
    trainable_state_dict = {k: v for k, v in posterior_model.state_dict().items() if v.requires_grad}
    torch.save(trainable_state_dict, posterior_path)
    logger.info(f"Saved only trainable parameters of posterior model to {posterior_path}")


@staticmethod
def _balora_from_pretrained(
    model: PeftModel,
    load_directory: str,
    posterior_model: nn.Module,
    **kwargs,
) -> PeftModel:
    """
    Loads LoRA adapter weights (via PEFT) + posterior_model checkpoint.

    Args:
        model:            base PeftModel (already wrapped with LoRA config)
        load_directory:   path to directory saved by save_pretrained()
        posterior_model:  instantiated posterior model (architecture must match)

    Returns:
        the model with BaLoRA patches and loaded weights
    """
    # Standard PEFT load
    model.load_adapter(load_directory, adapter_name="default", **kwargs)
    logger.info(f"Loaded LoRA adapter from {load_directory}")

    # Patch BaLoRA forwards
    add_balora_to_peft_model(model)

    # Load posterior weights
    posterior_path = os.path.join(load_directory, "posterior_model.pt")
    if not os.path.exists(posterior_path):
        raise FileNotFoundError(
            f"No posterior_model.pt found in {load_directory}. "
            f"Make sure the model was saved with _balora_save_pretrained()."
        )
    posterior_model.load_state_dict(torch.load(posterior_path, map_location="cpu"))
    logger.info(f"Loaded posterior model from {posterior_path}")

    return model, posterior_model

# ── Main Entry Point ─────────────────────────────────────────────────────────

def add_balora_to_peft_model(peft_model: PeftModel, balora_kl_loss : BaLoRAKLLoss = None) -> None:
    """
    Patches all LoRA layers in a PeftModel with BaLoRA forwards in-place,
    and attaches scatter_coefficients() as a method on the PeftModel.

    Usage:
        peft_model = get_peft_model(hf_model, lora_config)
        add_balora_to_peft_model(peft_model)

        # each forward pass:
        coefficients = posterior_model(bert_input_ids, bert_attention_mask)  # (n_lora_layers,)
        peft_model.scatter_coefficients(coefficients)
        output = peft_model(**batch)
    """
    if not isinstance(peft_model, PeftModel):
        raise TypeError(f"Expected a PeftModel, got {type(peft_model).__name__}")

    lora_layers = [
        (name, module)
        for name, module in peft_model.named_modules()
        if isinstance(module, LoraLayer)
    ]
    if not lora_layers:
        raise ValueError(
            "The provided PeftModel contains no LoRA layers. "
            "Make sure the model was initialized with a LoraConfig before calling add_balora_to_peft_model()."
        )

    # ── 1. Patch each LoRA layer with BaLoRA state + forward ─────────────────
    for name, module in lora_layers:
        module.balora_tol = 1e-12
        module.vad_alpha  = None
        setattr(module, "set_vad_alpha", _set_vad_alpha.__get__(module, module.__class__))

        if isinstance(module, Linear):
            setattr(module, "forward", balora_linear_forward.__get__(module, module.__class__))
            logger.info(f"Patched BaLoRA forward: {name} (Linear)")
        elif isinstance(module, Linear8bitLt):
            setattr(module, "forward", balora_8bitlinear_forward.__get__(module, module.__class__))
            logger.info(f"Patched BaLoRA forward: {name} (Linear8bitLt)")
        else:
            warnings.warn(
                f"Layer '{name}' is a LoraLayer but not Linear or Linear8bitLt "
                f"({type(module).__name__}) — skipping.",
                UserWarning,
            )

    # ── 2. Attach scatter_coefficients to the PeftModel ───────────────────────
    def scatter_coefficients(self, coefficients: torch.Tensor):
        """
        Scatter per-layer vad_alpha coefficients to BaLoRA-patched LoRA layers.

        Args:
            coefficients: (n_balora_layers,) — one scalar per layer,
                          in the same order as named_modules() traversal.
        """
        balora_layers = [
            module
            for _, module in self.named_modules()
            if isinstance(module, LoraLayer) and hasattr(module, "vad_alpha")
        ]
        if len(balora_layers) != coefficients.shape[0]:
            raise ValueError(
                f"Number of coefficients ({coefficients.shape[0]}) does not match "
                f"number of BaLoRA layers ({len(balora_layers)})."
            )
        for module, coeff in zip(balora_layers, coefficients):
            module.set_vad_alpha(coeff)

    setattr(
        peft_model,
        "scatter_coefficients",
        scatter_coefficients.__get__(peft_model, peft_model.__class__),
    )

    # ── 4. Save and loading the PeftModel  ────────────────────────────────────
    setattr(
        peft_model, "save_pretrained",
        _balora_save_pretrained.__get__(peft_model, peft_model.__class__),
    )
    peft_model.from_pretrained = _balora_from_pretrained

    # ── 5. Loss function ──────────────────────────────────────────────────────
    if balora_kl_loss is None:
        balora_kl_loss = BaLoRAKLLoss()
    setattr(peft_model, "balora_kl_loss", balora_kl_loss)

    return peft_model