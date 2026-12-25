from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

Gate = tuple[torch.Tensor, tuple[int, ...]]


def zero_state(
    n_qubits: int,
    batch: int = 1,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.complex64,
) -> torch.Tensor:
    psi = torch.zeros((batch, 2**n_qubits), dtype=dtype, device=device)
    psi[:, 0] = 1.0
    return psi.reshape((batch,) + (2,) * n_qubits)


def basis_states(
    n_qubits: int, device: torch.device | str | None = None, dtype: torch.dtype = torch.complex64
) -> torch.Tensor:
    eye = torch.eye(2**n_qubits, dtype=dtype, device=device)
    return eye.reshape((2**n_qubits,) + (2,) * n_qubits)


def n_qubits_of(psi: torch.Tensor) -> int:
    return psi.dim() - 1


def apply_1q(psi: torch.Tensor, U: torch.Tensor, q: int) -> torch.Tensor:
    x = psi.movedim(q + 1, -1)
    shape = x.shape
    x = x.reshape(shape[0], -1, 2)
    if U.dim() == 2:
        y = x @ U.transpose(0, 1)
    else:
        y = torch.bmm(x, U.transpose(1, 2))
    return y.reshape(shape).movedim(-1, q + 1)


def apply_2q(psi: torch.Tensor, U: torch.Tensor, q1: int, q2: int) -> torch.Tensor:
    if q1 == q2:
        raise ValueError("two-qubit gate needs two distinct qubits")
    x = psi.movedim((q1 + 1, q2 + 1), (-2, -1))
    shape = x.shape
    x = x.reshape(shape[0], -1, 4)
    if U.dim() == 2:
        y = x @ U.transpose(0, 1)
    else:
        y = torch.bmm(x, U.transpose(1, 2))
    return y.reshape(shape).movedim((-2, -1), (q1 + 1, q2 + 1))


def apply_gate(psi: torch.Tensor, U: torch.Tensor, qubits: Sequence[int]) -> torch.Tensor:
    if len(qubits) == 1:
        return apply_1q(psi, U, qubits[0])
    if len(qubits) == 2:
        return apply_2q(psi, U, qubits[0], qubits[1])
    raise NotImplementedError("only 1- and 2-qubit gates are supported")


def apply_gates(psi: torch.Tensor, gates: Sequence[Gate]) -> torch.Tensor:
    for U, qs in gates:
        psi = apply_gate(psi, U, qs)
    return psi


def probabilities(psi: torch.Tensor) -> torch.Tensor:
    return psi.real**2 + psi.imag**2


def expval_z(psi: torch.Tensor, q: int) -> torch.Tensor:
    p = probabilities(psi).movedim(q + 1, -1).reshape(psi.shape[0], -1, 2).sum(dim=1)
    return p[:, 0] - p[:, 1]


def expval_z_mean(psi: torch.Tensor, qubits: Sequence[int]) -> torch.Tensor:
    return torch.stack([expval_z(psi, q) for q in qubits], dim=0).mean(dim=0)


def inner(psi: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    b = psi.shape[0]
    return (psi.conj().reshape(b, -1) * phi.reshape(b, -1)).sum(dim=1)


_PAULI_NP = {
    0: np.eye(2, dtype=np.complex128),
    1: np.array([[0, 1], [1, 0]], dtype=np.complex128),
    2: np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    3: np.array([[1, 0], [0, -1]], dtype=np.complex128),
}


def pauli_matrix(idx: int, device=None, dtype: torch.dtype = torch.complex64) -> torch.Tensor:
    return torch.as_tensor(_PAULI_NP[idx], dtype=dtype, device=device)


def apply_pauli_string(psi: torch.Tensor, indices: Sequence[int]) -> torch.Tensor:
    for q, idx in enumerate(indices):
        if idx:
            psi = apply_1q(psi, pauli_matrix(idx, psi.device, psi.dtype), q)
    return psi


def expval_pauli_string(psi: torch.Tensor, indices: Sequence[int]) -> torch.Tensor:
    return inner(psi, apply_pauli_string(psi, indices)).real


def expval_pauli_terms(
    psi: torch.Tensor, indices: np.ndarray, coefs: np.ndarray | torch.Tensor
) -> torch.Tensor:
    out = torch.zeros(psi.shape[0], dtype=psi.real.dtype, device=psi.device)
    coefs = np.asarray(coefs, dtype=float) if not torch.is_tensor(coefs) else coefs
    for s in range(len(indices)):
        c = float(coefs[s])
        if c != 0.0:
            out = out + c * expval_pauli_string(psi, [int(v) for v in indices[s]])
    return out


def circuit_unitary(
    gates: Sequence[Gate],
    n_qubits: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.complex64,
) -> torch.Tensor:
    with torch.no_grad():
        detached = [(U.detach(), q) for U, q in gates]
        psi = apply_gates(basis_states(n_qubits, device, dtype), detached)
        return psi.reshape(2**n_qubits, 2**n_qubits).transpose(0, 1)


def apply_dense(psi: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
    shape = psi.shape
    return (psi.reshape(shape[0], -1) @ U.transpose(0, 1)).reshape(shape)


def expval_dense(psi: torch.Tensor, O: torch.Tensor) -> torch.Tensor:
    return inner(psi, apply_dense(psi, O)).real


def to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()
