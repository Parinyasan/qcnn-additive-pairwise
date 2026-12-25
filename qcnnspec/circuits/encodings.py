from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from .gates import rot

Gate = tuple[torch.Tensor, tuple[int, ...]]

DEAD_LETTER = {"x": 1, "y": 2}


@dataclass
class EncodingConfig:
    kind: str = "angle"
    eta: float = 1.0
    axis: str = "x"
    reupload_layers: int = 1
    patch_size: int = 1
    patch_axes: str = "xyz"

    def __post_init__(self) -> None:
        if self.kind not in ("angle", "angle_reupload", "patch"):
            raise ValueError(f"unknown encoding kind {self.kind!r}")
        if self.kind in ("angle", "angle_reupload") and self.axis not in DEAD_LETTER:
            raise ValueError("angle encoding must rotate about x or y (z acts trivially on |0>)")
        if self.kind != "angle_reupload":
            self.reupload_layers = 1
        if self.kind != "patch":
            self.patch_size = 1

    @classmethod
    def from_dict(cls, d: dict | None) -> EncodingConfig:
        return cls(**(d or {}))

    def to_dict(self) -> dict:
        return asdict(self)

    def signal_length(self, n_qubits: int) -> int:
        return n_qubits * self.patch_size

    def max_frequency(self) -> int:
        return self.reupload_layers

    @property
    def dead_letter(self) -> int | None:
        if self.kind in ("angle", "angle_reupload"):
            return DEAD_LETTER[self.axis]
        return None

    def gram_diag(self) -> np.ndarray | None:
        if self.kind in ("angle", "angle_reupload"):
            g = np.array([1.0, 0.5, 0.5, 0.5])
            g[self.dead_letter] = 0.0
            return g
        return None

    def qubit_rotations(self, n_qubits: int) -> list[list[tuple[int, str]]]:
        if self.kind == "patch":
            p = self.patch_size
            axes = self.patch_axes
            return [[(i * p + j, axes[j % len(axes)]) for j in range(p)] for i in range(n_qubits)]
        return [[(i, self.axis)] for i in range(n_qubits)]


def encoding_gates(cfg: EncodingConfig, x: torch.Tensor, n_qubits: int) -> list[Gate]:
    if x.shape[1] != cfg.signal_length(n_qubits):
        raise ValueError(
            f"signal length {x.shape[1]} != expected {cfg.signal_length(n_qubits)} for {cfg.kind}"
        )
    gates: list[Gate] = []
    for q, rots in enumerate(cfg.qubit_rotations(n_qubits)):
        for sample, axis in rots:
            gates.append((rot(cfg.eta * x[:, sample], axis), (q,)))
    return gates


def single_qubit_states(cfg: EncodingConfig, x: torch.Tensor, n_qubits: int) -> torch.Tensor:
    B = x.shape[0]
    cd = torch.complex128 if x.dtype == torch.float64 else torch.complex64
    out = []
    for rots in cfg.qubit_rotations(n_qubits):
        psi = torch.zeros((B, 2), dtype=cd, device=x.device)
        psi[:, 0] = 1.0
        for sample, axis in rots:
            U = rot(cfg.eta * x[:, sample], axis)
            psi = torch.einsum("bij,bj->bi", U, psi)
        out.append(psi)
    return torch.stack(out, dim=1)


def bloch_from_states(states: torch.Tensor) -> torch.Tensor:
    a, b = states[..., 0], states[..., 1]
    ab = a.conj() * b
    one = torch.ones_like(a.real)
    return torch.stack([one, 2 * ab.real, 2 * ab.imag, a.abs() ** 2 - b.abs() ** 2], dim=-1)


def bloch_vectors(cfg: EncodingConfig, x: torch.Tensor, n_qubits: int) -> torch.Tensor:
    return bloch_from_states(single_qubit_states(cfg, x, n_qubits))


def bloch_vectors_np(cfg: EncodingConfig, x: np.ndarray, n_qubits: int) -> np.ndarray:
    return bloch_vectors(cfg, torch.as_tensor(np.asarray(x, dtype=np.float64)), n_qubits).numpy()
