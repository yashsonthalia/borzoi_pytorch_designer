import math
from typing import Optional

import torch
import torch.nn as nn


class PoissonMultinomialLoss(nn.Module):
    """
    PyTorch port of poisson_multinomial(...) from the provided TF code.

    y_true, y_pred: [B, L, T]
      B = batch, L = sequence length, T = num targets/tasks

    reduction:
      - "none": returns [B, T] (matches TF function output shape)
      - "mean": returns scalar mean over B and T
      - "sum": returns scalar sum over B and T
    """

    def __init__(
        self,
        total_weight: float = 1.0,
        weight_range: float = 1.0,
        weight_exp: int = 4,
        epsilon: float = 1e-7,
        rescale: bool = False,
        reduction: str = "mean",
    ):
        super().__init__()
        if weight_range < 1:
            raise ValueError("Poisson Multinomial weight_range must be >= 1")

        self.total_weight = float(total_weight)
        self.weight_range = float(weight_range)
        self.weight_exp = int(weight_exp)
        self.epsilon = float(epsilon)
        self.rescale = bool(rescale)

        if reduction not in {"none", "mean", "sum"}:
            raise ValueError("reduction must be one of: 'none', 'mean', 'sum'")
        self.reduction = reduction

        # cache weights by length to avoid recomputing every call
        self._cached_L: Optional[int] = None
        self._cached_pos_w: Optional[torch.Tensor] = None  # [1, L, 1]

    def _position_weights(
        self, L: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if self.weight_range == 1.0:
            return torch.ones((1, L, 1), device=device, dtype=dtype)

        # positions like TF:
        # pos_start = -(L/2 - 0.5), positions = range(pos_start, pos_end) step 1
        positions = torch.arange(L, device=device, dtype=torch.float32) - (
            L / 2.0 - 0.5
        )

        # sigma = -pos_start / (log(weight_range)) ** (1 / weight_exp)
        # where -pos_start = (L/2 - 0.5)
        denom = math.log(self.weight_range) ** (1.0 / self.weight_exp)
        sigma = (L / 2.0 - 0.5) / denom

        w = torch.exp(-((positions / sigma) ** self.weight_exp))
        w = w / w.max()
        w = w.to(dtype=dtype).view(1, L, 1)
        return w

    def forward(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}"
            )
        if y_true.ndim != 3:
            raise ValueError(f"Expected [B, L, T], got {y_true.shape}")

        B, L, T = y_true.shape
        device, dtype = y_pred.device, y_pred.dtype

        # cache position weights by L/device/dtype
        if (
            self._cached_L != L
            or self._cached_pos_w is None
            or self._cached_pos_w.device != device
            or self._cached_pos_w.dtype != dtype
        ):
            self._cached_L = L
            self._cached_pos_w = self._position_weights(L, device, dtype)

        pos_w = self._cached_pos_w  # [1, L, 1]
        pos_w_sum = pos_w.sum()

        # weight both true and pred (TF multiplies both) :contentReference[oaicite:5]{index=5}
        yt = y_true * pos_w
        yp = y_pred * pos_w

        # sum across length axis -> [B, T] :contentReference[oaicite:6]{index=6}
        s_true = yt.sum(dim=1)
        s_pred = yp.sum(dim=1)

        # poisson(yt, yp) = yp - yt * log(yp + eps)  :contentReference[oaicite:7]{index=7}
        poisson_term = s_pred - s_true * torch.log(s_pred + self.epsilon)
        poisson_term = poisson_term / pos_w_sum  # :contentReference[oaicite:8]{index=8}

        # add epsilon to protect against tiny values :contentReference[oaicite:9]{index=9}
        yt = yt + self.epsilon
        yp = yp + self.epsilon

        # p_pred = y_pred / s_pred (broadcast over length) :contentReference[oaicite:10]{index=10}
        p_pred = yp / s_pred.unsqueeze(1)

        # multinomial term: -sum_len( y_true * log(p_pred) ) :contentReference[oaicite:11]{index=11}
        multinomial_term = -(yt * torch.log(p_pred)).sum(dim=1)
        multinomial_term = multinomial_term / pos_w_sum

        loss_raw = (
            multinomial_term + self.total_weight * poisson_term
        )  # :contentReference[oaicite:12]{index=12}
        if self.rescale:
            loss = (
                loss_raw * 2.0 / (1.0 + self.total_weight)
            )  # :contentReference[oaicite:13]{index=13}
        else:
            loss = loss_raw

        if self.reduction == "none":
            return loss  # [B, T]
        if self.reduction == "sum":
            return loss.sum()  # scalar
        return loss.mean()  # scalar
