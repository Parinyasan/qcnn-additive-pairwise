from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch import nn

from ..data.synthetic import Dataset


@dataclass
class TrainConfig:
    epochs: int = 50
    batch_size: int = 64
    lr: float = 0.05
    weight_decay: float = 0.0
    loss: str = "bce"
    out_scale_init: float = 3.0
    learn_output_affine: bool = True
    eval_every: int = 1
    seed: int = 0
    device: str = "auto"
    grad_clip: float | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class AffineHead(nn.Module):
    def __init__(self, base: nn.Module, scale: float = 3.0, learn: bool = True):
        super().__init__()
        self.base = base
        dtype = next(base.parameters()).dtype
        self.scale = nn.Parameter(torch.tensor(float(scale), dtype=dtype), requires_grad=learn)
        self.bias = nn.Parameter(torch.tensor(0.0, dtype=dtype), requires_grad=learn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * self.base(x) + self.bias


def _loss_fn(kind: str):
    if kind == "bce":
        return nn.BCEWithLogitsLoss()
    if kind == "mse":
        return nn.MSELoss()
    raise ValueError(kind)


def _targets(ds: Dataset, kind: str, dtype, device) -> torch.Tensor:
    if kind == "bce":
        return torch.as_tensor(ds.y, dtype=dtype, device=device)
    return torch.as_tensor(ds.g, dtype=dtype, device=device)


@torch.no_grad()
def predict(
    model: nn.Module,
    x: np.ndarray | torch.Tensor,
    batch: int = 512,
    dtype=torch.float32,
    device=None,
) -> np.ndarray:
    model.eval()
    xt = torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x, dtype=dtype, device=device)
    outs = [model(xt[i : i + batch]).detach().float().cpu() for i in range(0, xt.shape[0], batch)]
    return torch.cat(outs).numpy()


def evaluate(
    model: nn.Module,
    ds: Dataset,
    kind: str = "bce",
    batch: int = 512,
    dtype=torch.float32,
    device=None,
) -> dict:
    out = predict(model, ds.x, batch, dtype, device)
    if kind == "bce":
        pred = (out > 0).astype(int)
        acc = float((pred == ds.y).mean())
        p = 1 / (1 + np.exp(-out))
        eps = 1e-7
        loss = float(-np.mean(ds.y * np.log(p + eps) + (1 - ds.y) * np.log(1 - p + eps)))
        return {"acc": acc, "loss": loss}
    loss = float(np.mean((out - ds.g) ** 2))
    r2 = 1 - loss / max(float(np.var(ds.g)), 1e-12)
    return {"mse": loss, "r2": r2, "loss": loss}


def fit(
    model: nn.Module,
    train: Dataset,
    test: Dataset | None,
    cfg: TrainConfig,
    callbacks: list | None = None,
    verbose: bool = False,
) -> dict:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = _loss_fn(cfg.loss)
    x = torch.as_tensor(train.x, dtype=dtype, device=device)
    y = _targets(train, cfg.loss, dtype, device)
    n = x.shape[0]
    history: dict[str, list] = {
        "epoch": [],
        "train_loss": [],
        "train_metric": [],
        "test_metric": [],
        "time": [],
    }
    step = 0
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        running, count = 0.0, 0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            opt.zero_grad()
            out = model(x[idx])
            loss = loss_fn(out, y[idx])
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            step += 1
            loss_val = loss.detach().item()
            running += loss_val * len(idx)
            count += len(idx)
            for cb in callbacks or []:
                cb(step, epoch, model, loss_val)
        if (epoch + 1) % cfg.eval_every == 0 or epoch == cfg.epochs - 1:
            tr = evaluate(model, train, cfg.loss, dtype=dtype, device=device)
            te = (
                evaluate(model, test, cfg.loss, dtype=dtype, device=device)
                if test is not None
                else {}
            )
            history["epoch"].append(epoch + 1)
            history["train_loss"].append(running / max(count, 1))
            history["train_metric"].append(tr.get("acc", tr.get("r2")))
            history["test_metric"].append(te.get("acc", te.get("r2", np.nan)))
            history["time"].append(time.time() - t0)
            if verbose:
                print(
                    f"epoch {epoch + 1:4d}  loss {running / max(count, 1):.4f} "
                    f"train {history['train_metric'][-1]:.3f}  "
                    f"test {history['test_metric'][-1]:.3f}"
                )
    history["n_steps"] = step
    history["total_time"] = time.time() - t0
    return history
