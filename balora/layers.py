import math
from typing import List, Union
import torch
import torch.nn as nn
import bitsandbytes as bnb
import torch.nn.functional as F
from torch.distributions.multivariate_normal import MultivariateNormal


class BaLoRALayer:
    def __init__(self, rank: int, lora_alpha: int):
        super().__init__()
        if not isinstance(rank, int) or rank <= 0:
            raise ValueError("`rank` must be a positive integer.")
        if not isinstance(lora_alpha, int) or lora_alpha <= 0:
            raise ValueError("`lora_alpha` must be a positive integer.")
        self.tol = 1e-12
        self.r = rank
        self.lora_alpha = lora_alpha
        self.scaling = self.lora_alpha / self.r
        self.merged = False

    def print_value(self, name, value):
        print(f'{name}   min: {value.min().item()}, max: {value.max().item()}, mean: {value.mean().item()}, std: {value.std().item()}, dtype {value.dtype}')

    def broadcast_vad(self, vad_scale, shape_input, device, dtype):
        diff = len(shape_input) - vad_scale.ndim
        if diff > 0:
            vad_scale = vad_scale.view(*vad_scale.shape, *([1] * diff))
        return vad_scale.to(device=device, dtype=dtype)

    @property
    def _err_msg(self):
        return 'Variational adaptive dropout coefficients set to None, please use scatter_coefficient from balora.utils before the forward pass.'

class Linear(nn.Linear, BaLoRALayer):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 16,
        lora_alpha: int = 16,
        bias: bool = False,
        device=None,
        dtype=None,
    ):
        nn.Linear.__init__(
            self,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        BaLoRALayer.__init__(
            self,
            rank=rank,
            lora_alpha=lora_alpha,
        )

        # Actual trainable parameters
        self.weight_A = nn.Parameter(
            data=torch.zeros(
                size=(rank, in_features), dtype=dtype, device=device
            ),
            requires_grad=True,
        )
        self.weight_B = nn.Parameter(
            data=torch.zeros(
                size=(out_features, rank), dtype=dtype, device=device
            ),
            requires_grad=True,
        )
        # Freezing the pre-trained weight matrix
        self.weight.requires_grad = False
        # Initialize parameters, same as in
        # https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
        nn.init.kaiming_uniform_(self.weight_A, a=math.sqrt(5))
        nn.init.zeros_(self.weight_B)

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, "weight_A"):
            nn.init.kaiming_uniform_(self.weight_A, a=math.sqrt(5))
        if hasattr(self, "weight_B"):
            nn.init.zeros_(self.weight_B)

    def train(self, mode: bool = True):
        nn.Linear.train(self, mode)
        if mode:
            if self.merged:
                # Make sure that the weights are not merged
                merged_weights = torch.mm(self.weight_B, self.weight_A)
                self.weight.data -= merged_weights * self.scaling
                self.merged = False
        else:
            if not self.merged:
                # Merge the weights and mark it
                merged_weights = torch.mm(self.weight_B, self.weight_A)
                self.weight.data += merged_weights * self.scaling
                self.merged = True

    def forward(
        self,
        x: torch.Tensor,
    ):
        # === Inference (MAP estimate, no sampling) ===
        if not self.training:
            return F.linear(x, self.weight, bias=self.bias)

        # === Training ===

        # Broadcast VAD coefficients
        vad_alpha = self.broadcast_vad(self.vad_alpha, x.shape, x.device, x.dtype)

        # Mean path
        base_output = F.linear(x, self.weight, bias=self.bias)
        h = F.linear(x, self.weight_A)                   # (B, r)
        delta = F.linear(h, self.weight_B)               # (B, d_out)

        # Variance path: Var[z_i] = alpha * sum_j mu_ij^2 x_j^2
        h_sq = F.linear(x.pow(2), self.weight_A.pow(2)) # (B, r)
        var_z = vad_alpha * h_sq                         # (B, r)

        # Sample noise: eps ~ N(0, B diag(var_z) B^T)
        std_z = torch.sqrt(var_z + self.tol)             # (B, r)
        noise_d = F.linear(std_z * torch.randn_like(std_z), self.weight_B)


        return base_output + self.scaling * (delta) # + noise_d)


class Linear8bitLt(nn.Module, BaLoRALayer):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 16,
        lora_alpha: int = 16,
        bias: bool = False,
        has_fp16_weights : bool = True,
        threshold : float = 0.0,
        index=None,
        device=None,
        dtype=None,
    ):
        nn.Module.__init__(self)
        BaLoRALayer.__init__(
            self,
            rank=rank,
            lora_alpha=lora_alpha,
        )


        # === 8-bit base layer ===
        self.base_layer = bnb.nn.Linear8bitLt(
            in_features,
            out_features,
            bias=bias,
            has_fp16_weights=has_fp16_weights,
            index=index,
            threshold=threshold,
            device=device,
        )

        # Actual trainable parameters
        self.weight_A = nn.Parameter(
            data=torch.zeros(
                size=(rank, in_features), dtype=dtype, device=device
            ),
            requires_grad=True,
        )
        self.weight_B = nn.Parameter(
            data=torch.zeros(
                size=(out_features, rank), dtype=dtype, device=device
            ),
            requires_grad=True,
        )
        # Freezing the pre-trained weight matrix
        self.base_layer.requires_grad = False
        # Initialize parameters, same as in
        # https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
        nn.init.kaiming_uniform_(self.weight_A, a=math.sqrt(5))
        nn.init.zeros_(self.weight_B)

    def reset_parameters(self):
        self.base_layer.reset_parameters()
        if hasattr(self, "weight_A"):
            nn.init.kaiming_uniform_(self.weight_A, a=math.sqrt(5))
        if hasattr(self, "weight_B"):
            nn.init.zeros_(self.weight_B)

    def forward(
        self,
        x: torch.Tensor,
    ):

        requires_conversion = not torch.is_autocast_enabled()
        # === Inference (MAP estimate, no sampling) ===
        if not self.training:
            base_output = self.base_layer(x)
            if requires_conversion:
                expected_dtype = base_output.dtype
                compute_dtype = self.weight_A.dtype
                if x.dtype != compute_dtype:
                    x = x.to(compute_dtype)
            delta = F.linear(x, self.weight_B @ self.weight_A)
            if requires_conversion:
                delta = delta.to(expected_dtype)
            return base_output + delta

        # === Training (moment-matched Gaussian) ===

        # Broadcast VAD coefficients
        vad_alpha = self.broadcast_vad(self.vad_alpha, x.shape, x.device, x.dtype)

        # === Mean ===
        base_output = self.base_layer(x)

        if requires_conversion:
            expected_dtype = base_output.dtype
            compute_dtype = self.weight_A.dtype
            if x.dtype != compute_dtype:
                x = x.to(compute_dtype)

        h = F.linear(x, self.weight_A)                    # (B, r)
        h_sq = F.linear(x.pow(2), self.weight_A.pow(2))   # (B, r)
        delta = F.linear(h, self.weight_B)
        if requires_conversion:
            delta = delta.to(expected_dtype)
        mean = base_output + delta

        # === Low-rank noise ===
        diag_term = vad_alpha * h_sq                      # (B, r)
        sqrt_d = torch.sqrt(diag_term + self.tol)         # (B, r)
        z = torch.randn_like(sqrt_d)
        noise_d = F.linear(sqrt_d * z, self.weight_B)

        # === Diagonal noise (mode full only) ===

        if requires_conversion:
            noise_d = noise_d.to(expected_dtype)
        return mean + noise_d


class ConvBaLoRA(nn.Module, BaLoRALayer):
    def __init__(
        self,
        ConvModule: nn.Module,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        rank: int = 16,
        lora_alpha: int = 16,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
        padding_mode: str = "zeros",
        device=None,
        dtype=None,
    ):
        super(ConvBaLoRA, self).__init__()
        self.ConvModule = ConvModule(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
            device=device,
            dtype=dtype,
        )
        for name, param in self.ConvModule.named_parameters():
            self.register_parameter(name, param)
        if not bias:
            self.register_parameter("bias", None)

        BaLoRALayer.__init__(
            self,
            rank=rank,
            lora_alpha=lora_alpha,
        )

        # Actual trainable parameters
        if not all(
            x == self.ConvModule.kernel_size[0]
            for x in self.ConvModule.kernel_size
        ):
            raise ValueError(
                "Only similar size kernel in all dimensions expected."
            )
        self.weight_A = nn.Parameter(
            data=torch.zeros(
                size=(rank * kernel_size, in_channels * kernel_size),
                device=device,
                dtype=dtype,
            ),
            requires_grad=True,
        )
        self.weight_B = nn.Parameter(
            data=torch.zeros(
                size=(
                    out_channels
                    // self.ConvModule.groups
                    * kernel_size ** (self.ConvModule.weight.dim() - 3),
                    rank * kernel_size,
                ),
                device=device,
                dtype=dtype,
            ),
            requires_grad=True,
        )
        # Freezing the pre-trained weight matrix
        self.ConvModule.weight.requires_grad = False
        # Initialize parameters, same as in
        # https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
        nn.init.kaiming_uniform_(self.weight_A, a=math.sqrt(5))
        nn.init.zeros_(self.weight_B)

    def reset_parameters(self):
        nn.Conv1d.reset_parameters(self)
        if hasattr(self, "weight_A"):
            nn.init.kaiming_uniform_(self.weight_A, a=math.sqrt(5))
        if hasattr(self, "weight_B"):
            nn.init.zeros_(self.weight_B)

    def train(self, mode: bool = True):
        super(ConvBaLoRA, self).train(mode)
        if mode:
            if self.merged:
                # Make sure that the weights are not merged
                s = self.ConvModule.weight.shape
                merged_weights = torch.mm(self.weight_B, self.weight_A).view(s)
                self.ConvModule.weight.data -= merged_weights * self.scaling
                self.merged = False
        else:
            if not self.merged:
                # Merge the weights and mark it
                s = self.ConvModule.weight.shape
                merged_weights = torch.mm(self.weight_B, self.weight_A).view(s)
                self.ConvModule.weight.data += merged_weights * self.scaling
                self.merged = True

    def forward(
        self,
        x: torch.Tensor,
    ):
        raise NotImplementedError
        # === Shared attributes ===
        conv_weight = self.ConvModule.weight
        size = conv_weight.shape
        conv_forward = self.ConvModule._conv_forward
        # === Inference (MAP estimate, no sampling) ===
        if not self.training:
            return conv_forward(x, self.weight, self.bias)

        # === Training (moment-matched Gaussian) ===
        # 0. Broadcast vad coefficients
        vad_alpha = self.broadcast_vad(self.vad_alpha, x.shape, x.device, x.dtype)

        # 1. Compute deterministic mean
        base_output = conv_forward(x, conv_weight, self.bias)
        h = conv_forward(x, self.weight_A.view(size), None)
        h_sq = conv_forward(x.pow(2), self.weight_A.pow(2).view(size), None)
        lora_map_output = conv_forward(h, self.weight_B.view(size), None)
        mean = base_output + lora_map_output
        # 2. Compute variance term
        diag_term_not_reduced = vad_alpha * h_sq
        diag_term = diag_term_not_reduced.view(x.shape[0], self.r, -1)
        cov = torch.einsum('or,brp,kr->bopk', self.weight_B, diag_term, self.weight_B)
        cov = cov + 1e-6 * torch.eye(*cov.size(), out=torch.empty_like(cov))

        # 3. Reparameterized sample from Gaussian
        return mean + torch.sqrt(cov + self.tol) * torch.randn_like(mean)


class Conv1d(ConvBaLoRA):
    def __init__(self, *args, **kwargs):
        super(Conv1d, self).__init__(nn.Conv1d, *args, **kwargs)


class Conv2d(ConvBaLoRA):
    def __init__(self, *args, **kwargs):
        super(Conv2d, self).__init__(nn.Conv2d, *args, **kwargs)


class Conv3d(ConvBaLoRA):
    def __init__(self, *args, **kwargs):
        super(Conv3d, self).__init__(nn.Conv3d, *args, **kwargs)
