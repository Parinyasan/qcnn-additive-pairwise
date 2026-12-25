from __future__ import annotations

from collections.abc import Callable
from itertools import combinations
from math import comb

import numpy as np
import torch

from .pauli import PauliSum, paulisum_to_tensor

Function = Callable[[torch.Tensor], torch.Tensor]


def theta_grid(n: int, L: int) -> np.ndarray:
    M = 2 * L + 1
    m = np.indices((M,) * n).reshape(n, -1).T
    return 2 * np.pi * m / M


def evaluate_batched(
    f: Function,
    theta: np.ndarray | torch.Tensor,
    batch: int = 4096,
    device=None,
    dtype: torch.dtype = torch.float64,
) -> np.ndarray:
    th = torch.as_tensor(np.asarray(theta), dtype=dtype, device=device)
    out = []
    with torch.no_grad():
        for i in range(0, th.shape[0], batch):
            out.append(f(th[i : i + batch]).detach().double().cpu())
    return torch.cat(out).numpy()


def omega_grids(n: int, L: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    M = 2 * L + 1
    om = np.indices((M,) * n) - L
    k = np.count_nonzero(om, axis=0)
    l1 = np.sum(np.abs(om), axis=0)
    linf = np.max(np.abs(om), axis=0)
    return k, l1, linf


def grid_dft_coeffs(f: Function, n: int, L: int = 1, batch: int = 4096, device=None) -> np.ndarray:
    M = 2 * L + 1
    vals = evaluate_batched(f, theta_grid(n, L), batch=batch, device=device)
    F = vals.reshape((M,) * n)
    c = np.fft.fftn(F) / M**n
    return np.fft.fftshift(c)


def profile_from_coeffs(c: np.ndarray, L: int | None = None) -> dict[str, np.ndarray]:
    n = c.ndim
    L = (c.shape[0] - 1) // 2 if L is None else L
    k, l1, linf = omega_grids(n, L)
    e = np.abs(c) ** 2
    prof = {
        "order": np.bincount(k.ravel(), weights=e.ravel(), minlength=n + 1),
        "l1": np.bincount(l1.ravel(), weights=e.ravel(), minlength=n * L + 1),
        "linf": np.bincount(linf.ravel(), weights=e.ravel(), minlength=L + 1),
        "total": float(e.sum()),
    }
    cells = np.zeros((n * L + 1, n + 1))
    np.add.at(cells, (l1.ravel(), k.ravel()), e.ravel())
    prof["cells"] = cells
    return prof


def _single_qubit_transform(axis: str) -> np.ndarray:
    T = np.zeros((3, 4), dtype=np.complex128)
    T[1, 0] = 1.0
    if axis == "x":
        T[2, 2], T[0, 2] = 0.5j, -0.5j
        T[2, 3], T[0, 3] = 0.5, 0.5
    elif axis == "y":
        T[2, 1], T[0, 1] = -0.5j, 0.5j
        T[2, 3], T[0, 3] = 0.5, 0.5
    else:
        raise ValueError("axis must be x or y")
    return T


def fourier_coeffs_from_pauli(ps: PauliSum, axis: str = "x") -> np.ndarray:
    a = paulisum_to_tensor(ps).astype(np.complex128)
    T = _single_qubit_transform(axis)
    n = a.ndim
    for i in range(n):
        a = np.tensordot(a, T, axes=([i], [1]))
        a = np.moveaxis(a, -1, i)
    return a


def order_energy_from_pauli(
    ps: PauliSum, gram_diag: np.ndarray, max_k: int | None = None
) -> np.ndarray:
    ps = ps.merged()
    idx = ps.indices().astype(np.int64)
    g = np.asarray(gram_diag, dtype=float)
    factor = np.prod(g[idx], axis=1)
    energy = ps.coef**2 * factor
    w = ps.weights()
    max_k = ps.n if max_k is None else max_k
    out = np.zeros(max_k + 1)
    np.add.at(out, np.minimum(w, max_k), energy)
    return out


def weight_profile_from_pauli(ps: PauliSum, max_k: int | None = None) -> np.ndarray:
    return ps.weight_profile(max_k)


def _subset_basis(cs: torch.Tensor, subsets: torch.Tensor) -> torch.Tensor:
    B = cs.shape[0]
    C, k = subsets.shape
    g = cs[:, subsets, :]
    acc = torch.ones((B, C, 1), dtype=cs.dtype, device=cs.device)
    for j in range(k):
        acc = (acc[..., :, None] * g[:, :, j, None, :]).reshape(B, C, -1)
    return acc


def mc_order_energy(
    f: Function,
    n: int,
    k_max: int,
    n_samples: int = 4096,
    seed: int = 0,
    device=None,
    batch: int = 2048,
    mem_budget: float = 2e7,
    return_subsets: bool = False,
) -> dict:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    theta = torch.rand((n_samples, n), generator=gen, dtype=torch.float64) * (2 * np.pi)
    vals = torch.as_tensor(evaluate_batched(f, theta, batch=batch, device=device))
    dev = torch.device(device) if device is not None else torch.device("cpu")
    vals = vals.to(dev)
    theta = theta.to(dev)
    cs = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)
    half = n_samples // 2
    v1, v2 = vals[:half], vals[half : 2 * half]
    e_split = np.zeros(k_max + 1)
    e_plug = np.zeros(k_max + 1)
    e_plug_half = np.zeros((2, k_max + 1))
    m1, m2, m = v1.mean(), v2.mean(), vals.mean()
    e_split[0] = float(m1 * m2)
    e_plug[0] = float(m**2)
    e_plug_half[:, 0] = [float(m1**2), float(m2**2)]
    subset_energy: dict[tuple[int, ...], float] = {}
    for k in range(1, k_max + 1):
        subs = np.array(list(combinations(range(n), k)), dtype=np.int64)
        chunk = max(1, int(mem_budget // (n_samples * 2**k)))
        for s0 in range(0, len(subs), chunk):
            S = torch.as_tensor(subs[s0 : s0 + chunk], device=dev)
            basis = _subset_basis(cs, S)
            p1 = torch.einsum("b,bcm->cm", v1, basis[:half]) / half
            p2 = torch.einsum("b,bcm->cm", v2, basis[half : 2 * half]) / half
            p = torch.einsum("b,bcm->cm", vals, basis) / n_samples
            es = (2**k) * (p1 * p2).sum(dim=1)
            ep = (2**k) * (p**2).sum(dim=1)
            e_split[k] += float(es.sum())
            e_plug[k] += float(ep.sum())
            e_plug_half[0, k] += float((2**k) * (p1**2).sum())
            e_plug_half[1, k] += float((2**k) * (p2**2).sum())
            if return_subsets:
                for row, val in zip(subs[s0 : s0 + chunk], es.cpu().numpy()):
                    subset_energy[tuple(int(v) for v in row)] = float(val)
    total = float((vals**2).mean())
    total_half = np.array([float((v1**2).mean()), float((v2**2).mean())])
    out = {
        "order": e_split,
        "order_plugin": e_plug,
        "order_plugin_halves": e_plug_half,
        "total": total,
        "total_halves": total_half,
        "tail": total - float(e_split.sum()),
        "n_samples": n_samples,
        "k_max": k_max,
        "n_subsets": [comb(n, k) for k in range(k_max + 1)],
    }
    out["order_std"] = mc_order_energy_std(e_split, e_plug, n)
    if return_subsets:
        out["subsets"] = subset_energy
    return out


def mc_order_energy_std(
    order: np.ndarray, order_plugin: np.ndarray, n: int, eps: float = 1e-30
) -> np.ndarray:
    order = np.asarray(order, dtype=float)
    plug = np.asarray(order_plugin, dtype=float)
    d = np.clip(plug - order, 0.0, None)
    out = np.zeros_like(d)
    for k in range(1, d.shape[-1]):
        c = comb(n, k)
        if c:
            out[..., k] = 2.0 * np.sqrt(d[..., k] * (np.abs(order[..., k]) + d[..., k]) / c + eps)
    return out


def model_function(model, eta: float | None = None) -> Function:
    eta = model.cfg.encoding.eta if eta is None else eta

    def f(theta: torch.Tensor) -> torch.Tensor:
        x = (theta / eta).to(model.cfg.torch_dtype)
        return model(x)

    return f


def order_profile_correlation(e: np.ndarray, w: np.ndarray, eps: float = 1e-15) -> dict:
    e = np.asarray(e, float)
    w = np.asarray(w, float)
    k = min(len(e), len(w))
    e, w = e[:k], w[:k]
    mask = (e > eps) & (w > eps)
    lin = float(np.corrcoef(e, w)[0, 1]) if e.std() > 0 and w.std() > 0 else np.nan
    if mask.sum() >= 2:
        le, lw = np.log10(e[mask]), np.log10(w[mask])
        log = float(np.corrcoef(le, lw)[0, 1]) if le.std() > 0 and lw.std() > 0 else np.nan
    else:
        log = np.nan
    pe = e / e.sum() if e.sum() > 0 else e
    pw = w / w.sum() if w.sum() > 0 else w
    return {"pearson": lin, "pearson_log": log, "tv_distance": 0.5 * float(np.abs(pe - pw).sum())}
