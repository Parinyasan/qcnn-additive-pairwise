from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np

from ..circuits.gates import PAULI_1Q, PAULI_LABELS, pauli_basis_np

IDX_I, IDX_X, IDX_Y, IDX_Z = 0, 1, 2, 3
XBIT = np.array([0, 1, 1, 0], dtype=np.uint64)
ZBIT = np.array([0, 0, 1, 1], dtype=np.uint64)
IDX_FROM_XZ = np.array([0, 1, 3, 2], dtype=np.int8)
MAX_QUBITS = 64


def popcount(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.uint64)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(a).astype(np.int64)
    out = np.zeros(a.shape, dtype=np.int64)
    for q in range(MAX_QUBITS):
        out += ((a >> np.uint64(q)) & np.uint64(1)).astype(np.int64)
    return out


def indices_to_masks(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.asarray(idx, dtype=np.int64)
    if idx.ndim == 1:
        idx = idx[None, :]
    s, n = idx.shape
    x = np.zeros(s, dtype=np.uint64)
    z = np.zeros(s, dtype=np.uint64)
    for q in range(n):
        x |= XBIT[idx[:, q]] << np.uint64(q)
        z |= ZBIT[idx[:, q]] << np.uint64(q)
    return x, z


def masks_to_indices(x: np.ndarray, z: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.uint64)
    z = np.asarray(z, dtype=np.uint64)
    out = np.zeros((len(x), n), dtype=np.int8)
    for q in range(n):
        xb = ((x >> np.uint64(q)) & np.uint64(1)).astype(np.int64)
        zb = ((z >> np.uint64(q)) & np.uint64(1)).astype(np.int64)
        out[:, q] = IDX_FROM_XZ[xb + 2 * zb]
    return out


def label_to_indices(label: str) -> np.ndarray:
    return np.array([PAULI_LABELS.index(ch) for ch in label.upper()], dtype=np.int64)


def indices_to_label(idx: np.ndarray) -> str:
    return "".join(PAULI_LABELS[int(i)] for i in idx)


@dataclass
class PauliSum:
    n: int
    x: np.ndarray
    z: np.ndarray
    coef: np.ndarray

    @classmethod
    def empty(cls, n: int) -> PauliSum:
        return cls(n, np.zeros(0, np.uint64), np.zeros(0, np.uint64), np.zeros(0, float))

    @classmethod
    def from_indices(cls, idx: np.ndarray, coef, n: int | None = None) -> PauliSum:
        idx = np.asarray(idx, dtype=np.int64)
        if idx.ndim == 1:
            idx = idx[None, :]
        n = idx.shape[1] if n is None else n
        x, z = indices_to_masks(idx)
        return cls(n, x, z, np.broadcast_to(np.asarray(coef, float), (len(x),)).copy())

    @classmethod
    def from_labels(cls, labels: list[str], coef=1.0) -> PauliSum:
        idx = np.stack([label_to_indices(lab) for lab in labels])
        return cls.from_indices(idx, coef)

    @classmethod
    def single(cls, n: int, q: int, pauli: int | str = IDX_Z, coef: float = 1.0) -> PauliSum:
        p = PAULI_LABELS.index(pauli) if isinstance(pauli, str) else int(pauli)
        idx = np.zeros((1, n), dtype=np.int64)
        idx[0, q] = p
        return cls.from_indices(idx, coef, n)

    @classmethod
    def z_mean(cls, n: int, qubits: list[int]) -> PauliSum:
        idx = np.zeros((len(qubits), n), dtype=np.int64)
        for r, q in enumerate(qubits):
            idx[r, q] = IDX_Z
        return cls.from_indices(idx, 1.0 / len(qubits), n)

    def __len__(self) -> int:
        return len(self.coef)

    def indices(self) -> np.ndarray:
        return masks_to_indices(self.x, self.z, self.n)

    def labels(self) -> list[str]:
        return [indices_to_label(row) for row in self.indices()]

    def weights(self) -> np.ndarray:
        return popcount(self.x | self.z)

    def norm2(self) -> float:
        return float(np.sum(self.merged().coef ** 2))

    def is_xfree_mask(self) -> np.ndarray:
        return (self.x & ~self.z) == np.uint64(0)

    def xfree(self) -> PauliSum:
        m = self.is_xfree_mask()
        return PauliSum(self.n, self.x[m], self.z[m], self.coef[m])

    def copy(self) -> PauliSum:
        return PauliSum(self.n, self.x.copy(), self.z.copy(), self.coef.copy())

    def merged(self, tol: float = 0.0) -> PauliSum:
        if len(self) == 0:
            return self
        order = np.lexsort((self.z, self.x))
        x, z, c = self.x[order], self.z[order], self.coef[order]
        new = np.ones(len(x), dtype=bool)
        new[1:] = (x[1:] != x[:-1]) | (z[1:] != z[:-1])
        starts = np.flatnonzero(new)
        csum = np.add.reduceat(c, starts)
        x, z = x[starts], z[starts]
        keep = np.abs(csum) > tol
        return PauliSum(self.n, x[keep], z[keep], csum[keep])

    def truncated(self, max_weight: int | None) -> PauliSum:
        if max_weight is None:
            return self
        m = self.weights() <= max_weight
        return PauliSum(self.n, self.x[m], self.z[m], self.coef[m])

    def scaled(self, factor: float) -> PauliSum:
        return PauliSum(self.n, self.x, self.z, self.coef * factor)

    def __add__(self, other: PauliSum) -> PauliSum:
        assert self.n == other.n
        return PauliSum(
            self.n,
            np.concatenate([self.x, other.x]),
            np.concatenate([self.z, other.z]),
            np.concatenate([self.coef, other.coef]),
        ).merged()

    def dot(self, other: PauliSum) -> float:
        a, b = self.merged(), other.merged()
        ka = a.x.astype(object) * (1 << 64) + a.z.astype(object)
        kb = b.x.astype(object) * (1 << 64) + b.z.astype(object)
        da = dict(zip(ka.tolist(), a.coef.tolist()))
        return float(sum(da.get(k, 0.0) * c for k, c in zip(kb.tolist(), b.coef.tolist())))

    def weight_profile(self, max_k: int | None = None, xfree_only: bool = False) -> np.ndarray:
        ps = self.merged()
        if xfree_only:
            ps = ps.xfree()
        max_k = ps.n if max_k is None else max_k
        w = ps.weights()
        prof = np.zeros(max_k + 1)
        np.add.at(prof, np.minimum(w, max_k), ps.coef**2)
        if w.max(initial=0) > max_k:
            prof[max_k] -= np.sum(ps.coef[w > max_k] ** 2)
        return prof

    def to_dense(self) -> np.ndarray:
        dim = 2**self.n
        if 16.0 * dim * dim > 8 * 2**30:
            raise ValueError(
                f"to_dense would need {16.0 * dim * dim / 2**30:.1f} GiB for n={self.n}"
            )
        out = np.zeros((dim, dim), dtype=np.complex128)
        merged = self.merged()
        for row, coef in zip(merged.indices(), merged.coef):
            term = np.array([[1.0 + 0j]])
            for q in range(self.n):
                term = np.kron(term, PAULI_1Q[int(row[q])])
            out += coef * term
        return out


def ptm(U: np.ndarray, m: int) -> np.ndarray:
    U = np.asarray(U, dtype=np.complex128)
    basis = pauli_basis_np(m)
    ud = U.conj().T
    heis = np.einsum("ij,pjk,kl->pil", ud, basis, U)
    M = np.einsum("pil,qli->pq", heis, basis).real / (2**m)
    return M


def dense_to_pauli_tensor(O: np.ndarray, n: int | None = None) -> np.ndarray:
    O = np.asarray(O)
    n = int(round(np.log2(O.shape[0]))) if n is None else n
    A = O.reshape((2,) * (2 * n))
    T = np.transpose(PAULI_1Q, (0, 2, 1)) / 2.0
    for i in range(n):
        A = np.tensordot(A, T, axes=([i, n], [1, 2]))
        A = np.moveaxis(A, -1, i)
    if np.iscomplexobj(A):
        if np.max(np.abs(A.imag), initial=0.0) > 1e-6 * max(1.0, np.max(np.abs(A.real))):
            raise ValueError("operator is not Hermitian: Pauli coefficients are not real")
        A = A.real
    return A


def pauli_tensor_to_dense(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    n = a.ndim
    A = a.astype(np.complex128)
    for i in range(n):
        A = np.tensordot(A, PAULI_1Q, axes=([2 * i], [0]))
        A = np.moveaxis(A, [-2, -1], [2 * i, 2 * i + 1])
    perm = list(range(0, 2 * n, 2)) + list(range(1, 2 * n, 2))
    return np.transpose(A, perm).reshape(2**n, 2**n)


def pauli_tensor_to_sum(a: np.ndarray, tol: float = 1e-12) -> PauliSum:
    a = np.asarray(a)
    n = a.ndim
    nz = np.argwhere(np.abs(a) > tol)
    coef = a[tuple(nz.T)] if len(nz) else np.zeros(0)
    return PauliSum.from_indices(nz.astype(np.int64), coef, n) if len(nz) else PauliSum.empty(n)


def paulisum_to_tensor(ps: PauliSum) -> np.ndarray:
    if ps.n > 13:
        raise ValueError("dense tensor is only meant for n <= 13")
    out = np.zeros((4,) * ps.n)
    ps = ps.merged()
    if len(ps):
        np.add.at(out, tuple(ps.indices().astype(np.int64).T), ps.coef)
    return out


def enumerate_strings(
    n: int, max_weight: int, xfree: bool = False, min_weight: int = 0
) -> np.ndarray:
    letters = [IDX_Y, IDX_Z] if xfree else [IDX_X, IDX_Y, IDX_Z]
    rows = []
    for k in range(min_weight, max_weight + 1):
        for supp in combinations(range(n), k):
            for lets in product(letters, repeat=k):
                row = np.zeros(n, dtype=np.int64)
                row[list(supp)] = lets
                rows.append(row)
    return np.stack(rows) if rows else np.zeros((0, n), dtype=np.int64)


def count_strings(n: int, max_weight: int, xfree: bool = False) -> int:
    from math import comb

    base = 2 if xfree else 3
    return sum(comb(n, k) * base**k for k in range(max_weight + 1))
