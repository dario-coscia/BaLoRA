"""
Utils module.
"""

import re
import os
import json
import logging
import warnings
from typing import Any
from dataclasses import dataclass, field, asdict
import torch
import torch.nn as nn
import torch.nn.functional as F
import bitsandbytes as bnb
from .layers import BaLoRALayer, Linear, Linear8bitLt, Conv1d, Conv2d, Conv3d
from .loss import BaLoRAKLLoss

logger = logging.getLogger(__name__)


# =========== Hooks & Model Modification functions =========== #

_avail_modules = [nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d]


def _get_full_path(module: nn.Module, parent_path: str = ""):
    for name, child in module.named_children():
        full_path = f"{parent_path}.{name}" if parent_path else name
        yield full_path, module, name, child
        yield from _get_full_path(child, full_path)


def is_balora_eligible(module: nn.Module) -> bool:
    return isinstance(module, (nn.Linear, bnb.nn.Linear8bitLt, nn.Conv1d, nn.Conv2d, nn.Conv3d))


def find_balora_paths(model: nn.Module) -> list[str]:
    return [
        name
        for name, module in model.named_modules()
        if isinstance(module, BaLoRALayer)
    ]


def _match_target_modules(full_path: str, target_modules: str | list[str]) -> bool:
    """
    - str:       treated as a regex pattern matched against the full path.
    - list[str]: each entry tried as (1) exact full-path match, (2) suffix match.
    """
    if isinstance(target_modules, str):
        return bool(re.search(target_modules, full_path))
    for target in target_modules:
        if full_path == target or full_path.endswith(target):
            return True
    return False


def count_balora_candidates(model: nn.Module, target_modules: str | list[str] = r".*") -> int:
    return sum(
        1
        for full_path, _, _, child in _get_full_path(model)
        if _match_target_modules(full_path, target_modules) and is_balora_eligible(child)
    )


def _mark_only_balora_as_trainable(model: nn.Module, bias: str = "none") -> None:
    valid_bias_options = {"none", "all", "balora_only"}
    if bias not in valid_bias_options:
        raise ValueError(f"Invalid bias option '{bias}'. Choose from {valid_bias_options}.")

    for name, param in model.named_parameters():
        if "weight_A" in name or "weight_B" in name:
            param.requires_grad = True
        elif "bias" in name and bias == "all":
            param.requires_grad = True
        else:
            param.requires_grad = False

    if bias == "balora_only":
        for module in model.modules():
            if isinstance(module, BaLoRALayer) and getattr(module, "bias", None) is not None:
                module.bias.requires_grad = True


def _inject_balora_layers(
    model: nn.Module,
    r: int = 16,
    lora_alpha: int = 16,
    target_modules: str | list[str] = r".*",
    mark_trainable: bool = True,
    bias: bool = False,
    dtype=None,
) -> None:

    if dtype is None:
        dtype = torch.float32

    is_balora_injected = False

    for full_path, parent, name, child in _get_full_path(model):

        if not _match_target_modules(full_path, target_modules):
            continue
        if not is_balora_eligible(child):
            continue

        new_layer = None

        if isinstance(child, bnb.nn.Linear8bitLt):
            new_layer = Linear8bitLt(
                in_features=child.in_features,
                out_features=child.out_features,
                bias=bias, lora_alpha=lora_alpha, rank=r, dtype=dtype,
                has_fp16_weights=child.state.has_fp16_weights,
                threshold=child.state.threshold,
                index=child.index,
            )
            new_layer.base_layer = new_layer.base_layer.to(child.weight.device)
            new_layer.base_layer.load_state_dict(child.state_dict())

        elif isinstance(child, nn.Linear):
            new_layer = Linear(
                in_features=child.in_features, out_features=child.out_features,
                bias=bias, lora_alpha=lora_alpha, rank=r, dtype=dtype,
            )
            new_layer.weight.data.copy_(child.weight.data)
            if child.bias is not None and bias:
                new_layer.bias.data.copy_(child.bias.data)

        elif isinstance(child, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            Layer = {nn.Conv1d: Conv1d, nn.Conv2d: Conv2d, nn.Conv3d: Conv3d}[type(child)]
            new_layer = Layer(
                in_channels=child.in_channels, out_channels=child.out_channels,
                kernel_size=child.kernel_size[0], stride=child.stride,
                padding=child.padding, dilation=child.dilation,
                groups=child.groups, padding_mode=child.padding_mode,
                bias=bias, lora_alpha=lora_alpha, rank=r, dtype=dtype,
            )
            new_layer.weight.data.copy_(child.weight.data)
            if child.bias is not None and bias:
                new_layer.bias.data.copy_(child.bias.data)

        else:
            continue

        setattr(parent, name, new_layer)
        is_balora_injected = True

    if not is_balora_injected:
        raise RuntimeError("No valid BaLoRA layers matched the given target_modules.")

    if mark_trainable:
        _mark_only_balora_as_trainable(model)

# =========== Save / Load =========== #

def _balora_save_pretrained(self, save_directory: str, posterior_model: nn.Module, **kwargs) -> None:
    """
    Saves:
        {save_directory}/
            balora_weights.pt     ← weight_A / weight_B of every BaLoRALayer
            balora_config.json    ← serialised BaLoRAConfig (minus nn.Module)
            posterior_model.pt    ← trainable params of the posterior model
    """
    os.makedirs(save_directory, exist_ok=True)

    # BaLoRA adapter weights
    balora_state = {
        k: v for k, v in self.state_dict().items()
        if "weight_A" in k or "weight_B" in k
    }
    torch.save(balora_state, os.path.join(save_directory, "balora_weights.pt"))
    logger.info(f"Saved BaLoRA adapter weights → {save_directory}/balora_weights.pt")

    # Config
    cfg: BaLoRAConfig = self._balora_config
    cfg_dict = {k: v for k, v in asdict(cfg).items() if k != "posterior_model"}
    with open(os.path.join(save_directory, "balora_config.json"), "w") as f:
        json.dump(cfg_dict, f, indent=4)
    logger.info(f"Saved BaLoRA config → {save_directory}/balora_config.json")

    # Posterior model (trainable params only)
    trainable_sd = {k: v for k, v in posterior_model.state_dict().items() if v.requires_grad}
    torch.save(trainable_sd, os.path.join(save_directory, "posterior_model.pt"))
    logger.info(f"Saved posterior model → {save_directory}/posterior_model.pt")


@staticmethod
def _balora_from_pretrained(
    model: nn.Module,
    posterior_model: nn.Module,
    load_directory: str,
    map_location: str | torch.device = "cpu",
    **kwargs,
) -> nn.Module:
    """
    Loads BaLoRA weights + config + posterior model into already-instantiated
    model and posterior_model. Re-injects and re-patches BaLoRA in-place.
    """
    # Config
    cfg_path = os.path.join(load_directory, "balora_config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"No balora_config.json found in {load_directory}")
    with open(cfg_path) as f:
        cfg_dict = json.load(f)

    cfg = BaLoRAConfig(**cfg_dict)

    # Re-inject + re-patch
    add_balora_to_model(model, cfg)

    # Restore adapter weights
    weights_path = os.path.join(load_directory, "balora_weights.pt")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"No balora_weights.pt found in {load_directory}")
    _, unexpected = model.load_state_dict(
        torch.load(weights_path, map_location=map_location), strict=False
    )
    if unexpected:
        warnings.warn(f"Unexpected keys loading BaLoRA weights: {unexpected}")
    logger.info(f"Loaded BaLoRA adapter weights ← {weights_path}")

    # Restore posterior model
    post_path = os.path.join(load_directory, "posterior_model.pt")
    if not os.path.exists(post_path):
        raise FileNotFoundError(f"No posterior_model.pt found in {load_directory}")
    _, unexpected_p = posterior_model.load_state_dict(
        torch.load(post_path, map_location=map_location), strict=False
    )
    if unexpected_p:
        warnings.warn(f"Unexpected keys loading posterior model: {unexpected_p}")
    logger.info(f"Loaded posterior model ← {post_path}")

    return model, posterior_model


# =========== BaLoRA Config =========== #

@dataclass
class BaLoRAConfig:
    r: int = 16
    lora_alpha: int = 16
    target_modules: str | list[str] = field(default_factory=lambda: r".*")
    mark_trainable: bool = True


# =========== Main Entry Point =========== #

def add_balora_to_model(model: nn.Module, config: BaLoRAConfig, balora_kl_loss: BaLoRAKLLoss = None) -> nn.Module:
    """
    Injects BaLoRA into a plain nn.Module in-place.

    Usage:
        config = BaLoRAConfig(
            r               = 8,
            lora_alpha      = 16,
            target_modules  = ["q_proj", "v_proj"],
        )
        add_balora_to_model(model, config)

        # Each forward pass:
        coefficients = encoder(x)                    # (n_balora_layers, ...)
        model.scatter_coefficients(coefficients)
        loss = criterion(model(x), y) + model.balora_kl_loss(coefficients)
        loss.backward()

        # Checkpoint:
        model.save_pretrained("ckpt/", posterior_model=encoder)
        model, encoder = model.from_pretrained(model, encoder, "ckpt/")
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"Expected nn.Module, got {type(model).__name__}")
    if not isinstance(config, BaLoRAConfig):
        raise TypeError(f"Expected BaLoRAConfig, got {type(config).__name__}")

    # ── 1. Layer injection ────────────────────────────────────────────────────
    _inject_balora_layers(
        model,
        r              = config.r,
        lora_alpha     = config.lora_alpha,
        target_modules = config.target_modules,
        mark_trainable = config.mark_trainable,
    )

    # ── 2. scatter_coefficients ───────────────────────────────────────────────
    def _scatter_coefficients(self, coefficients: torch.Tensor) -> None:
        balora_layers = [
            m for _, m in self.named_modules()
            if isinstance(m, BaLoRALayer) and hasattr(m, "vad_alpha")
        ]
        if coefficients.shape[0] != len(balora_layers):
            raise ValueError(
                f"coefficients length ({coefficients.shape[0]}) != "
                f"number of BaLoRA layers ({len(balora_layers)})."
            )
        for module, coeff in zip(balora_layers, coefficients):
            module.vad_alpha = coeff

    setattr(model, "scatter_coefficients", _scatter_coefficients.__get__(model, model.__class__))

    # ── 4 & 5. save_pretrained / from_pretrained ──────────────────────────────
    setattr(model, "save_pretrained", _balora_save_pretrained.__get__(model, model.__class__))
    model.from_pretrained = _balora_from_pretrained

    # ── 6. KL loss ────────────────────────────────────────────────────────────
    if balora_kl_loss is None:
        balora_kl_loss = BaLoRAKLLoss()
    setattr(model, "balora_kl_loss", balora_kl_loss)

    # ── 7. Store config ───────────────────────────────────────────────────────
    model._balora_config = config

    return model