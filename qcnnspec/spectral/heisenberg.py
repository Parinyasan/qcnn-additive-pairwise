from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from .pauli import IDX_FROM_XZ, XBIT, ZBIT, PauliSum, ptm

GateNP = tuple[np.ndarray, tuple[int, ...]]


def _as_numpy(U) -> np.ndarray:
    if torch.is_tensor(U):
        return U.detach().cpu().numpy().astype(np.complex128)
    return np.asarray(U, dtype=np.complex128)


def _local_q_masks(qubits: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.uint64]:
    m = len(qubits)
    qx = np.zeros(4**m, dtype=np.uint64)
    qz = np.zeros(4**m, dtype=np.uint64)
    clear = np.uint64(0)
    for j, qubit in enumerate(qubits):
        shift = m - 1 - j
        digit = (np.arange(4**m) // (4**shift)) % 4
        qx |= XBIT[digit] << np.uint64(qubit)
        qz |= ZBIT[digit] << np.uint64(qubit)
        clear |= np.uint64(1) << np.uint64(qubit)
    return qx, qz, ~clear


def apply_ptm(obs: PauliSum, M: np.ndarray, qubits: Sequence[int], tol: float = 1e-12) -> PauliSum:
    if len(obs) == 0:
        return obs
    m = len(qubits)
    p = np.zeros(len(obs), dtype=np.int64)
    for qubit in qubits:
        xb = ((obs.x >> np.uint64(qubit)) & np.uint64(1)).astype(np.int64)
        zb = ((obs.z >> np.uint64(qubit)) & np.uint64(1)).astype(np.int64)
        p = p * 4 + IDX_FROM_XZ[xb + 2 * zb]
    rows = M[p]
    newcoef = obs.coef[:, None] * rows
    qx, qz, clear = _local_q_masks(qubits)
    x0 = obs.x & clear
    z0 = obs.z & clear
    newx = x0[:, None] | qx[None, :]
    newz = z0[:, None] | qz[None, :]
    keep = np.abs(newcoef) > tol
    out = PauliSum(obs.n, newx[keep], newz[keep], newcoef[keep])
    del m
    return out.merged(tol)


def heisenberg_propagate(
    obs: PauliSum,
    gates: Sequence[GateNP],
    max_weight: int | None = None,
    tol: float = 1e-12,
    return_history: bool = False,
):
    history = []
    ptm_cache: dict[int, np.ndarray] = {}
    for U, qs in reversed(list(gates)):
        key = id(U)
        if key not in ptm_cache:
            ptm_cache[key] = ptm(_as_numpy(U), len(qs))
        obs = apply_ptm(obs, ptm_cache[key], tuple(int(q) for q in qs), tol)
        discarded = 0.0
        if max_weight is not None:
            w = obs.weights()
            heavy = w > max_weight
            if heavy.any():
                discarded = float(np.sum(obs.coef[heavy] ** 2))
                obs = PauliSum(obs.n, obs.x[~heavy], obs.z[~heavy], obs.coef[~heavy])
        history.append((len(obs), discarded))
    if return_history:
        return obs, history
    return obs


def expval_product_state(
    ps: PauliSum,
    bloch: np.ndarray | torch.Tensor,
    chunk: int = 20000,
) -> np.ndarray | torch.Tensor:
    idx = ps.indices().astype(np.int64)
    coef = ps.coef
    use_torch = torch.is_tensor(bloch)
    B, n = bloch.shape[0], bloch.shape[1]
    if use_torch:
        out = torch.zeros(B, dtype=bloch.dtype, device=bloch.device)
        idx_t = torch.as_tensor(idx, device=bloch.device)
        coef_t = torch.as_tensor(coef, dtype=bloch.dtype, device=bloch.device)
        for s0 in range(0, len(coef), chunk):
            sl = slice(s0, min(s0 + chunk, len(coef)))
            vals = torch.ones((B, sl.stop - sl.start), dtype=bloch.dtype, device=bloch.device)
            for q in range(n):
                col = idx_t[sl, q]
                if bool((col != 0).any()):
                    vals = vals * bloch[:, q, :][:, col]
            out = out + vals @ coef_t[sl]
        return out
    bloch = np.asarray(bloch)
    out = np.zeros(B, dtype=float)
    for s0 in range(0, len(coef), chunk):
        sl = slice(s0, min(s0 + chunk, len(coef)))
        vals = np.ones((B, sl.stop - sl.start))
        for q in range(n):
            col = idx[sl, q]
            if np.any(col != 0):
                vals *= bloch[:, q, :][:, col]
        out += vals @ coef[sl]
    return out
