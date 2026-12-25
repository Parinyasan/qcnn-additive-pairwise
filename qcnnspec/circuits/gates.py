from __future__ import annotations

from functools import cache

import numpy as np
import scipy.linalg
import torch

I2 = np.eye(2, dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
PAULI_1Q = np.stack([I2, X, Y, Z])
PAULI_LABELS = "IXYZ"
H_GATE = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128)
SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)


@cache
def pauli_basis_np(n: int) -> np.ndarray:
    mats = [np.ones((1, 1), dtype=np.complex128)]
    for _ in range(n):
        mats = [np.kron(m, p) for m in mats for p in PAULI_1Q]
    return np.stack(mats)


def su4_generators_np() -> np.ndarray:
    return pauli_basis_np(2)[1:]


def _cdtype(theta: torch.Tensor) -> torch.dtype:
    return torch.complex128 if theta.dtype == torch.float64 else torch.complex64


def rx(theta: torch.Tensor) -> torch.Tensor:
    theta = torch.as_tensor(theta)
    cd = _cdtype(theta)
    c = torch.cos(theta / 2).to(cd)
    s = torch.sin(theta / 2).to(cd)
    return torch.stack([torch.stack([c, -1j * s], -1), torch.stack([-1j * s, c], -1)], -2)


def ry(theta: torch.Tensor) -> torch.Tensor:
    theta = torch.as_tensor(theta)
    cd = _cdtype(theta)
    c = torch.cos(theta / 2).to(cd)
    s = torch.sin(theta / 2).to(cd)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def rz(theta: torch.Tensor) -> torch.Tensor:
    theta = torch.as_tensor(theta)
    cd = _cdtype(theta)
    e = torch.exp(-0.5j * theta.to(cd))
    zero = torch.zeros_like(e)
    return torch.stack([torch.stack([e, zero], -1), torch.stack([zero, e.conj()], -1)], -2)


_ROT = {"x": rx, "y": ry, "z": rz}


def rot(theta: torch.Tensor, axis: str) -> torch.Tensor:
    return _ROT[axis.lower()](theta)


def _basis_torch(device, dtype) -> torch.Tensor:
    return torch.as_tensor(su4_generators_np(), dtype=dtype, device=device)


def su4_from_params(theta: torch.Tensor) -> torch.Tensor:
    theta = torch.as_tensor(theta)
    cd = _cdtype(theta)
    basis = _basis_torch(theta.device, cd)
    ham = torch.einsum("...k,kij->...ij", theta.to(cd), basis)
    return torch.linalg.matrix_exp(-1j * ham)


def he_block(theta: torch.Tensor) -> torch.Tensor:
    theta = torch.as_tensor(theta)
    cd = _cdtype(theta)
    a = rz(theta[2]) @ ry(theta[0])
    b = rz(theta[3]) @ ry(theta[1])
    c = rz(theta[6]) @ ry(theta[4])
    d = rz(theta[7]) @ ry(theta[5])
    cnot = torch.as_tensor(CNOT, dtype=cd, device=theta.device)
    return torch.kron(c, d) @ cnot @ torch.kron(a, b)


def su2_zyz(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return rz(c) @ ry(b) @ rz(a)


def controlled_pair(theta: torch.Tensor) -> torch.Tensor:
    theta = torch.as_tensor(theta)
    v0 = su2_zyz(theta[0], theta[1], theta[2])
    v1 = su2_zyz(theta[3], theta[4], theta[5])
    return torch.block_diag(v0, v1)


def n_params(gate_set: str) -> int:
    return {"su4": 15, "he": 8}[gate_set]


def conv_gate(gate_set: str, theta: torch.Tensor) -> torch.Tensor:
    if gate_set == "su4":
        return su4_from_params(theta)
    if gate_set == "he":
        return he_block(theta)
    raise ValueError(f"unknown gate set {gate_set!r}")


def haar_unitary(dim: int, rng: np.random.Generator) -> np.ndarray:
    zmat = (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))) / np.sqrt(2)
    q, r = np.linalg.qr(zmat)
    d = np.diag(r)
    return q * (d / np.abs(d))


def su4_params_from_unitary(U: np.ndarray) -> np.ndarray:
    U = np.asarray(U, dtype=np.complex128)
    U = U / np.linalg.det(U) ** 0.25
    ham = 1j * scipy.linalg.logm(U)
    ham = 0.5 * (ham + ham.conj().T)
    gens = su4_generators_np()
    return np.array([np.real(np.trace(ham @ p)) / 4.0 for p in gens])


def effective_init(gate_set: str, scheme: str) -> str:
    if scheme == "haar" and gate_set != "su4":
        return "uniform"
    return scheme


def random_conv_params(gate_set: str, rng: np.random.Generator, scheme: str = "haar") -> np.ndarray:
    k = n_params(gate_set)
    if scheme == "haar":
        if gate_set != "su4":
            scheme = "uniform"
        else:
            return su4_params_from_unitary(haar_unitary(4, rng))
    if scheme == "uniform":
        return rng.uniform(-np.pi, np.pi, size=k)
    if scheme == "small":
        return rng.normal(0.0, 0.1, size=k)
    raise ValueError(f"unknown init scheme {scheme!r}")
