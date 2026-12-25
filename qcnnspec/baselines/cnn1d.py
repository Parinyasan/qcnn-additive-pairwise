from __future__ import annotations

import numpy as np
import torch
from torch import nn


class CNN1D(nn.Module):
    def __init__(
        self,
        n_in: int,
        n_stages: int,
        channels: int | list[int] = 2,
        kernel_size: int = 3,
        pool: str = "max",
        stride: int = 2,
        act: str = "relu",
        padding_mode: str = "circular",
        input: str = "raw",
        eta: float = 1.0,
    ):
        super().__init__()
        if input not in ("raw", "trig"):
            raise ValueError(f"input must be 'raw' or 'trig', got {input!r}")
        self.input, self.eta = input, float(eta)
        chans = [channels] * n_stages if isinstance(channels, int) else list(channels)
        assert len(chans) == n_stages
        layers: list[nn.Module] = []
        c_prev, length = (2 if input == "trig" else 1), n_in
        acts = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}
        for c in chans:
            layers.append(
                nn.Conv1d(
                    c_prev, c, kernel_size, padding=kernel_size // 2, padding_mode=padding_mode
                )
            )
            layers.append(acts[act]())
            if pool != "none" and length >= stride:
                layers.append(nn.MaxPool1d(stride) if pool == "max" else nn.AvgPool1d(stride))
                length = length // stride
            c_prev = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(c_prev * max(length, 1), 1)
        self.n_in = n_in

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input == "trig":
            th = self.eta * x
            h = torch.stack([torch.cos(th), torch.sin(th)], dim=1)
        else:
            h = x.unsqueeze(1)
        h = self.features(h)
        return self.head(h.flatten(1)).squeeze(-1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_matched_cnn(
    n_in: int,
    n_stages: int,
    target_params: int,
    tol: float = 0.2,
    kernel_size: int = 3,
    pool: str = "max",
    stride: int = 2,
    max_channels: int = 256,
    input: str = "raw",
    eta: float = 1.0,
) -> tuple[CNN1D, dict]:
    best, best_err, best_c = None, np.inf, None
    for c in range(1, max_channels + 1):
        m = CNN1D(n_in, n_stages, c, kernel_size, pool, stride, input=input, eta=eta)
        err = abs(count_params(m) - target_params) / max(target_params, 1)
        if err < best_err:
            best, best_err, best_c = m, err, c
        if count_params(m) > 2 * target_params:
            break
    report = {
        "n_params": count_params(best),
        "target": int(target_params),
        "channels": best_c,
        "rel_error": float(best_err),
        "within_tol": bool(best_err <= tol),
        "input": input,
    }
    return best, report


def make_wide_cnn(
    n_in: int, n_stages: int, target_params: int, factor: int = 10, **kw
) -> tuple[CNN1D, dict]:
    return make_matched_cnn(n_in, n_stages, factor * target_params, tol=0.3, **kw)
