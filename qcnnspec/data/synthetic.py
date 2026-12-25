from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Term = tuple[tuple[int, ...], tuple[int, ...], float]


@dataclass
class Dataset:
    x: np.ndarray
    y: np.ndarray
    g: np.ndarray
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.y)

    def split(self, frac_train: float = 0.7, seed: int = 0) -> tuple[Dataset, Dataset]:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(self))
        n_tr = int(round(frac_train * len(self)))
        tr, te = perm[:n_tr], perm[n_tr:]
        return (
            Dataset(self.x[tr], self.y[tr], self.g[tr], dict(self.meta, split="train")),
            Dataset(self.x[te], self.y[te], self.g[te], dict(self.meta, split="test")),
        )


def _sample_indices(
    n_sig: int, k: int, locality: str, window: int, rng: np.random.Generator
) -> tuple[int, ...]:
    if k > n_sig:
        raise ValueError("interaction order larger than signal length")
    if locality == "local":
        window = max(window, k)
        start = int(rng.integers(0, n_sig))
        block = [(start + j) % n_sig for j in range(window)]
        idx = rng.choice(block, size=k, replace=False)
    elif locality == "long":
        min_sep = max(1, n_sig // (2 * k)) if k > 1 else 1
        for _ in range(1000):
            idx = np.sort(rng.choice(n_sig, size=k, replace=False))
            gaps = np.diff(np.concatenate([idx, [idx[0] + n_sig]]))
            if k == 1 or gaps.min() >= min_sep:
                break
    else:
        raise ValueError("locality must be 'local' or 'long'")
    return tuple(int(i) for i in np.sort(idx))


def make_order_k_terms(
    n_sig: int, k: int, n_terms: int, locality: str, window: int, rng: np.random.Generator
) -> list[Term]:
    terms: list[Term] = []
    for _ in range(n_terms):
        idx = _sample_indices(n_sig, k, locality, window, rng)
        funcs = tuple(int(v) for v in rng.integers(0, 2, size=k))
        terms.append((idx, funcs, float(rng.normal())))
    return terms


def eval_terms(x: np.ndarray, terms: list[Term], freq: float = 1.0) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    g = np.zeros(x.shape[0])
    for idx, funcs, alpha in terms:
        prod = np.ones(x.shape[0])
        for j, fcode in zip(idx, funcs):
            prod *= np.sin(freq * x[:, j]) if fcode else np.cos(freq * x[:, j])
        g += alpha * prod
    return g


def eval_terms_torch(x, terms: list[Term], freq: float = 1.0):
    import torch

    g = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
    for idx, funcs, alpha in terms:
        prod = torch.ones(x.shape[0], dtype=x.dtype, device=x.device)
        for j, fcode in zip(idx, funcs):
            prod = prod * (torch.sin(freq * x[:, j]) if fcode else torch.cos(freq * x[:, j]))
        g = g + alpha * prod
    return g


def make_order_k_dataset(
    n_sig: int,
    k: int,
    n_samples: int,
    noise_sigma: float = 0.0,
    seed: int = 0,
    locality: str = "local",
    window: int | None = None,
    n_terms: int | None = None,
    x_range: tuple[float, float] = (-np.pi, np.pi),
) -> Dataset:
    rng = np.random.default_rng(seed)
    window = 2 * k if window is None else window
    n_terms = n_sig if n_terms is None else n_terms
    terms = make_order_k_terms(n_sig, k, n_terms, locality, window, rng)
    x = rng.uniform(x_range[0], x_range[1], size=(n_samples, n_sig))
    g = eval_terms(x, terms)
    thr = float(np.median(g))
    y = (g > thr).astype(np.int64)
    if noise_sigma > 0:
        x = x + noise_sigma * rng.normal(size=x.shape)
    meta = {
        "family": "order_k",
        "k": k,
        "n_sig": n_sig,
        "locality": locality,
        "window": window,
        "n_terms": n_terms,
        "noise_sigma": noise_sigma,
        "seed": seed,
        "threshold": thr,
        "terms": [(list(i), list(f), a) for i, f, a in terms],
        "x_range": list(x_range),
    }
    return Dataset(x.astype(np.float32), y, g, meta)


def make_spectral_band_dataset(
    n_sig: int,
    n_samples: int,
    band: tuple[float, float],
    seed: int = 0,
    n_components: int = 3,
    noise_sigma: float = 0.05,
) -> Dataset:
    rng = np.random.default_rng(seed)
    j = np.arange(n_sig)
    x = np.zeros((n_samples, n_sig))
    g = np.zeros(n_samples)
    for s in range(n_samples):
        nu = rng.uniform(0.5, n_sig / 2, size=n_components)
        amp = rng.uniform(0.2, 1.0, size=n_components)
        phase = rng.uniform(0, 2 * np.pi, size=n_components)
        sig = np.sum(
            amp[:, None] * np.cos(2 * np.pi * nu[:, None] * j[None, :] / n_sig + phase[:, None]),
            axis=0,
        )
        inband = (nu >= band[0]) & (nu < band[1])
        g[s] = np.sum(amp[inband] ** 2)
        x[s] = sig
    x = x + noise_sigma * rng.normal(size=x.shape)
    x = np.pi * x / np.max(np.abs(x), axis=1, keepdims=True)
    thr = float(np.median(g))
    y = (g > thr).astype(np.int64)
    meta = {
        "family": "spectral_band",
        "band": list(band),
        "n_sig": n_sig,
        "seed": seed,
        "threshold": thr,
    }
    return Dataset(x.astype(np.float32), y, g, meta)


def make_multifrequency_regression(
    n_sig: int, n_samples: int, orders: tuple[int, ...] = (1, 2, 3), seed: int = 0
) -> Dataset:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-np.pi, np.pi, size=(n_samples, n_sig))
    g = np.zeros(n_samples)
    all_terms = []
    for k in orders:
        terms = make_order_k_terms(n_sig, k, n_sig, "local", 2 * k, rng)
        gk = eval_terms(x, terms)
        scale = 1.0 / max(np.std(gk), 1e-12)
        terms = [(i, f, a * scale) for i, f, a in terms]
        g += eval_terms(x, terms)
        all_terms += [(list(i), list(f), a, k) for i, f, a in terms]
    g = g / max(np.std(g), 1e-12)
    meta = {
        "family": "multifreq_regression",
        "orders": list(orders),
        "n_sig": n_sig,
        "seed": seed,
        "terms": all_terms,
    }
    return Dataset(x.astype(np.float32), g.astype(np.float32), g, meta)


def anova_order_energies(
    terms: list[Term], n_sig: int, k_max: int, n_samples: int = 20000, seed: int = 0
) -> np.ndarray:
    from ..spectral.fourier import mc_order_energy

    def f(theta):
        return eval_terms_torch(theta, terms)

    return mc_order_energy(f, n_sig, k_max, n_samples=n_samples, seed=seed)["order"]
