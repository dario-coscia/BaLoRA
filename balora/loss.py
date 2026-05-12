import torch
import torch.nn as nn
import math

class BaLoRAKLLoss(nn.Module):
    def __init__(self, prior_probability: float = 0.8, reduction : str = "mean"):
        super().__init__()
        assert prior_probability > 0 and prior_probability < 1
        assert reduction in ["mean", "sum", "none"], "Available reductions include: mean, sum, and none."
        self.p = torch.tensor([prior_probability])
        self.reduction = reduction
        # dynamical scaling
        init_coeff = torch.tensor([math.log(2.0)])
        self._kl_scale = self._kl_fn_raw(init_coeff).item()

    def _kl_fn_raw(self, coeff: torch.Tensor) -> torch.Tensor:
        p = self.p.to(coeff.device)
        term1 = (coeff + 1.) * (1.0 - p) / p
        term2 = torch.log(p / (1.0 - p)) - 1
        term3 = -torch.log(coeff)
        kl = 0.5 * (term1 + term2 + term3)
        if self.reduction == "mean":
            return kl.mean()
        if self.reduction == "sum":
            return kl.sum()

    def _kl_fn(self, coeff: torch.Tensor) -> torch.Tensor:
        return self._kl_fn_raw(coeff) / self._kl_scale

    def forward(self, coefficients : torch.Tensor):
        return self._kl_fn(coefficients)