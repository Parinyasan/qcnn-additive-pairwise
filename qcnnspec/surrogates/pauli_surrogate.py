from __future__ import annotations

import logging
from itertools import combinations, product

import numpy as np
import torch
from torch import nn

from ..circuits.encodings import EncodingConfig, bloch_vectors
from ..spectral.fourier import order_energy_from_pauli
from ..spectral.heisenberg import expval_product_state
from ..spectral.pauli import PauliSum

_log = logging.getLogger(__name__)


class TruncatedPauliSurrogate:
    def __init__(self, model, max_weight: int | None, propagate_weight: int | None = None):
        self.encoding: EncodingConfig = model.cfg.encoding
        self.n_qubits = model.n_qubits
        self.max_weight = max_weight
        if propagate_weight is None:
            self.propagate_weight = max_weight
            self.observable: PauliSum = model.heisenberg_observable(max_weight=max_weight)
            self.n_strings_propagated = len(self.observable)
            self.late_discarded = 0.0
        else:
            if max_weight is None:
                raise ValueError("late truncation needs a final weight: max_weight is None")
            if int(propagate_weight) < int(max_weight):
                raise ValueError(
                    f"propagate_weight={propagate_weight} must be >= max_weight={max_weight}"
                )
            self.propagate_weight = int(propagate_weight)
            propagated = model.heisenberg_observable(max_weight=self.propagate_weight)
            self.n_strings_propagated = len(propagated)
            self.observable = propagated.truncated(max_weight)
            self.late_discarded = float(
                np.sum(propagated.coef**2) - np.sum(self.observable.coef**2)
            )
            del propagated
        dead = self.encoding.dead_letter
        if dead is not None:
            idx = self.observable.indices()
            keep = ~(idx == dead).any(axis=1)
            self.observable_eval = PauliSum(
                self.n_qubits,
                self.observable.x[keep],
                self.observable.z[keep],
                self.observable.coef[keep],
            )
        else:
            self.observable_eval = self.observable

    def __call__(self, x) -> torch.Tensor:
        xt = torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x, dtype=torch.float64)
        bloch = bloch_vectors(self.encoding, xt, self.n_qubits)
        return expval_product_state(self.observable_eval, bloch)

    def predict(self, x) -> np.ndarray:
        with torch.no_grad():
            return self(x).cpu().numpy()

    def weight_profile(self) -> np.ndarray:
        return self.observable.weight_profile()

    def order_energy(self) -> np.ndarray:
        gram = self.encoding.gram_diag()
        if gram is None:
            raise ValueError("order energy via the identity needs an angle encoding")
        return order_energy_from_pauli(self.observable, gram)

    def n_strings(self) -> int:
        return len(self.observable)


def _ratio_se(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    ma, mb = float(np.mean(a)), float(np.mean(b))
    if mb == 0.0:
        return np.nan, np.nan
    r = ma / mb
    if len(a) < 2:
        return r, np.nan
    infl = (a - r * b) / mb
    return r, float(np.std(infl, ddof=1) / np.sqrt(len(a)))


def surrogate_fit_metrics(f, g) -> dict:
    f = np.asarray(f, dtype=float).ravel()
    g = np.asarray(g, dtype=float).ravel()
    if f.shape != g.shape:
        raise ValueError(f"shape mismatch {f.shape} vs {g.shape}")
    n = len(f)
    sq = np.sqrt(n) if n > 1 else np.nan

    def mean_se(v):
        return float(np.mean(v)), (float(np.std(v, ddof=1) / sq) if n > 1 else np.nan)

    f2, f2_se = mean_se(f**2)
    g2, g2_se = mean_se(g**2)
    cross, cross_se = mean_se(f * g)
    align, align_se = _ratio_se(f * g, g**2)
    lost, lost_se = _ratio_se((f - g) ** 2, f**2)
    return {
        "n_samples": n,
        "f2": f2,
        "f2_se": f2_se,
        "g2": g2,
        "g2_se": g2_se,
        "cross": cross,
        "cross_se": cross_se,
        "alignment": align,
        "alignment_se": align_se,
        "explained": 1.0 - lost,
        "explained_se": lost_se,
    }


class LowOrderFourierModel(nn.Module):
    def __init__(self, n_sig: int, max_order: int, eta: float = 1.0):
        super().__init__()
        self.n_sig, self.max_order, self.eta = n_sig, max_order, eta
        subsets, funcs = [], []
        for k in range(1, max_order + 1):
            for S in combinations(range(n_sig), k):
                for f in product((0, 1), repeat=k):
                    subsets.append(list(S) + [-1] * (max_order - k))
                    funcs.append(list(f) + [0] * (max_order - k))
        self.register_buffer("subsets", torch.as_tensor(np.array(subsets, dtype=np.int64)))
        self.register_buffer("funcs", torch.as_tensor(np.array(funcs, dtype=np.int64)))
        self.n_features = len(subsets)
        self.linear = nn.Linear(self.n_features, 1)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        th = self.eta * x
        cs = torch.stack([torch.cos(th), torch.sin(th)], dim=-1)
        B = x.shape[0]
        feats = torch.ones((B, self.n_features), dtype=x.dtype, device=x.device)
        for j in range(self.max_order):
            idx = self.subsets[:, j]
            valid = idx >= 0
            if not bool(valid.any()):
                break
            g = cs[:, idx.clamp(min=0), :]
            fj = self.funcs[:, j]
            val = torch.where(fj[None, :] == 1, g[..., 1], g[..., 0])
            feats = feats * torch.where(valid[None, :], val, torch.ones_like(val))
        return feats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.features(x)).squeeze(-1)

    @torch.no_grad()
    def fit_ridge(self, x: torch.Tensor, y: torch.Tensor, lam: float = 1e-3) -> None:
        F = self.features(x).double()
        F1 = torch.cat([F, torch.ones(F.shape[0], 1, dtype=F.dtype, device=F.device)], dim=1)
        yt = y.to(F.dtype)
        B, P = F1.shape
        if P <= B:
            A = F1.T @ F1
            rhs = F1.T @ yt
        else:
            A = F1 @ F1.T
            rhs = yt
        eye = torch.eye(A.shape[0], dtype=F.dtype, device=F.device)
        try:
            sol = torch.linalg.solve(A + lam * eye, rhs)
        except torch.linalg.LinAlgError:
            rel = lam * float(A.diagonal().mean())
            _log.warning(
                "ridge with lam=%.1e is singular (P=%d, B=%d); using the relative ridge %.2e",
                lam,
                P,
                B,
                rel,
            )
            try:
                sol = torch.linalg.solve(A + rel * eye, rhs)
            except torch.linalg.LinAlgError:
                _log.warning("relative ridge singular as well; minimum-norm least squares")
                sol = torch.linalg.lstsq(A + rel * eye, rhs.unsqueeze(1)).solution.squeeze(1)
        w = sol if P <= B else F1.T @ sol
        self.linear.weight.copy_(w[:-1][None, :].to(self.linear.weight.dtype))
        self.linear.bias.copy_(w[-1:].to(self.linear.bias.dtype))
