from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch import nn

from ..sim import statevector as sv
from .encodings import EncodingConfig, encoding_gates
from .gates import controlled_pair, conv_gate, effective_init, n_params, random_conv_params
from .pooling import POOLING_KINDS, pool_indices, pool_pairs

Gate = tuple[torch.Tensor, tuple[int, ...]]


@dataclass
class Stage:
    active: list[int]
    conv_pairs: list[list[tuple[int, int]]]
    kept: list[int]
    pool_pairs: list[tuple[int, int]]

    @property
    def has_conv(self) -> bool:
        return len(self.conv_pairs) > 0

    @property
    def pools(self) -> bool:
        return len(self.kept) < len(self.active)


@dataclass
class QCNNConfig:
    n_qubits: int = 8
    gate_set: str = "su4"
    pooling: str = "trace"
    stride: int = 2
    conv_reps: int = 1
    share_sublayers: bool = True
    n_final: int = 1
    readout: str = "z_final"
    periodic: bool = True
    periodic_odd: bool = True
    n_stages: int | None = None
    init: str = "haar"
    dtype: str = "float32"
    encoding: EncodingConfig = field(default_factory=EncodingConfig)
    share_gates: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.encoding, dict):
            self.encoding = EncodingConfig.from_dict(self.encoding)
        if self.pooling not in POOLING_KINDS:
            raise ValueError(f"pooling must be one of {POOLING_KINDS}")
        if self.gate_set not in ("su4", "he"):
            raise ValueError("gate_set must be 'su4' or 'he'")
        if self.stride < 2:
            raise ValueError("stride must be >= 2")
        if isinstance(self.share_gates, str):
            low = self.share_gates.strip().lower()
            if low not in ("true", "false"):
                raise ValueError(f"share_gates must be a boolean, got {self.share_gates!r}")
            self.share_gates = low == "true"
        self.share_gates = bool(self.share_gates)

    @classmethod
    def from_dict(cls, d: dict) -> QCNNConfig:
        d = dict(d)
        d["encoding"] = EncodingConfig.from_dict(d.get("encoding"))
        return cls(**d)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["encoding"] = self.encoding.to_dict()
        return d

    @property
    def torch_dtype(self) -> torch.dtype:
        return torch.float64 if self.dtype == "float64" else torch.float32

    @property
    def complex_dtype(self) -> torch.dtype:
        return torch.complex128 if self.dtype == "float64" else torch.complex64


def brickwall_pairs(
    active: list[int], periodic: bool = True, periodic_odd: bool = True
) -> list[list[tuple[int, int]]]:
    n = len(active)
    if n < 2:
        return []
    if n == 2:
        return [[(active[0], active[1])]]
    sub_a = [(active[i], active[i + 1]) for i in range(0, n - 1, 2)]
    sub_b = [(active[i], active[i + 1]) for i in range(1, n - 1, 2)]
    subs = [sub_a, sub_b] if sub_b else [sub_a]
    if periodic:
        wrap = (active[n - 1], active[0])
        if n % 2 == 0:
            sub_b.append(wrap)
        elif periodic_odd:
            subs.append([wrap])
    return subs


def _strided_stages(
    n: int,
    stride: int,
    n_final: int,
    periodic: bool,
    measure_cond: bool,
    periodic_odd: bool = True,
) -> list[Stage]:
    active = list(range(n))
    stages: list[Stage] = []
    while True:
        conv = brickwall_pairs(active, periodic, periodic_odd)
        if len(active) <= n_final:
            if conv:
                stages.append(Stage(active, conv, list(active), []))
            break
        kept, _disc = pool_indices(active, stride)
        pairs = pool_pairs(active, stride) if measure_cond else []
        stages.append(Stage(active, conv, kept, pairs))
        active = kept
    return stages


def build_stages(cfg: QCNNConfig) -> list[Stage]:
    if cfg.pooling == "none":
        ref = _strided_stages(cfg.n_qubits, cfg.stride, cfg.n_final, cfg.periodic, False)
        n_layers = cfg.n_stages or sum(1 for s in ref if s.has_conv)
        active = list(range(cfg.n_qubits))
        conv = brickwall_pairs(active, cfg.periodic, cfg.periodic_odd)
        return [Stage(active, conv, list(active), []) for _ in range(n_layers)]
    return _strided_stages(
        cfg.n_qubits,
        cfg.stride,
        cfg.n_final,
        cfg.periodic,
        cfg.pooling == "measure_cond",
        cfg.periodic_odd,
    )


def final_qubits(cfg: QCNNConfig, stages: list[Stage]) -> list[int]:
    if cfg.pooling == "none":
        return list(range(cfg.n_qubits)) if cfg.readout == "z_mean" else [0]
    kept = stages[-1].kept if stages else list(range(cfg.n_qubits))
    return list(kept) if cfg.readout == "z_mean" else [kept[0]]


class QCNN(nn.Module):
    def __init__(self, cfg: QCNNConfig, seed: int = 0, device: torch.device | str | None = None):
        super().__init__()
        self.cfg = cfg
        self.stages = build_stages(cfg)
        self.readout_qubits = final_qubits(cfg, self.stages)
        self._device = torch.device(device) if device is not None else torch.device("cpu")
        rng = np.random.default_rng(seed)
        k = n_params(cfg.gate_set)
        conv_params = []
        pool_params = []
        for t, st in enumerate(self.stages):
            reps = cfg.encoding.reupload_layers if t == 0 else 1
            if not cfg.share_gates:
                n_sub = max(1, sum(len(sub) for sub in st.conv_pairs))
            elif cfg.share_sublayers:
                n_sub = 1
            else:
                n_sub = max(1, len(st.conv_pairs))
            arr = np.zeros((reps, cfg.conv_reps, n_sub, k))
            for idx in np.ndindex(reps, cfg.conv_reps, n_sub):
                arr[idx] = random_conv_params(cfg.gate_set, rng, cfg.init)
            conv_params.append(nn.Parameter(torch.tensor(arr, dtype=cfg.torch_dtype)))
            if st.pool_pairs:
                shape = (6,) if cfg.share_gates else (len(st.pool_pairs), 6)
                init = (
                    rng.uniform(-np.pi, np.pi, size=shape)
                    if cfg.init != "small"
                    else rng.normal(0, 0.1, shape)
                )
                pool_params.append(nn.Parameter(torch.tensor(init, dtype=cfg.torch_dtype)))
            else:
                pool_params.append(nn.Parameter(torch.zeros(0, dtype=cfg.torch_dtype)))
        self.conv_params = nn.ParameterList(conv_params)
        self.pool_params = nn.ParameterList(pool_params)
        self.to(self._device)

    @property
    def n_qubits(self) -> int:
        return self.cfg.n_qubits

    @property
    def device(self) -> torch.device:
        return self.conv_params[0].device

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_vector(self) -> np.ndarray:
        return torch.cat([p.detach().flatten() for p in self.parameters()]).cpu().numpy()

    def set_parameter_vector(self, vec: np.ndarray) -> None:
        vec = torch.as_tensor(vec, dtype=self.cfg.torch_dtype, device=self.device)
        i = 0
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(vec[i : i + p.numel()].reshape(p.shape))
                i += p.numel()

    def describe(self) -> dict:
        return {
            "n_qubits": self.n_qubits,
            "gate_set": self.cfg.gate_set,
            "pooling": self.cfg.pooling,
            "stride": self.cfg.stride,
            "n_stages": len(self.stages),
            "active_per_stage": [len(s.active) for s in self.stages],
            "readout_qubits": self.readout_qubits,
            "n_params": self.n_trainable(),
            "n_two_qubit_gates": sum(len(g[1]) == 2 for g in self.gates()),
            "periodic": self.cfg.periodic,
            "periodic_odd": self.cfg.periodic_odd,
            "share_gates": self.cfg.share_gates,
            "init": effective_init(self.cfg.gate_set, self.cfg.init),
        }

    def conv_layer_gates(self, t: int, reupload_index: int = 0) -> list[Gate]:
        st = self.stages[t]
        gates: list[Gate] = []
        params = self.conv_params[t][reupload_index]
        if not self.cfg.share_gates:
            for r in range(self.cfg.conv_reps):
                g = 0
                for sub in st.conv_pairs:
                    for a, b in sub:
                        gates.append((conv_gate(self.cfg.gate_set, params[r, g]), (a, b)))
                        g += 1
            return gates
        for r in range(self.cfg.conv_reps):
            for s_idx, sub in enumerate(st.conv_pairs):
                theta = params[r, 0 if self.cfg.share_sublayers else s_idx]
                U = conv_gate(self.cfg.gate_set, theta)
                for a, b in sub:
                    gates.append((U, (a, b)))
        return gates

    def pool_layer_gates(self, t: int) -> list[Gate]:
        st = self.stages[t]
        if not st.pool_pairs:
            return []
        if not self.cfg.share_gates:
            p = self.pool_params[t]
            return [(controlled_pair(p[i]), (d, k)) for i, (d, k) in enumerate(st.pool_pairs)]
        CV = controlled_pair(self.pool_params[t])
        return [(CV, (d, k)) for d, k in st.pool_pairs]

    def stage_gates(self, t: int) -> list[Gate]:
        gates: list[Gate] = []
        reps = self.cfg.encoding.reupload_layers if t == 0 else 1
        for l in range(reps):
            gates += self.conv_layer_gates(t, l)
        gates += self.pool_layer_gates(t)
        return gates

    def gates(self, upto_stage: int | None = None) -> list[Gate]:
        last = len(self.stages) if upto_stage is None else upto_stage + 1
        out: list[Gate] = []
        for t in range(last):
            out += self.stage_gates(t)
        return out

    def gates_numpy(
        self, upto_stage: int | None = None
    ) -> list[tuple[np.ndarray, tuple[int, ...]]]:
        return [(sv.to_numpy(U).astype(np.complex128), qs) for U, qs in self.gates(upto_stage)]

    def readout_paulisum(self):
        from ..spectral.pauli import PauliSum

        if len(self.readout_qubits) == 1:
            return PauliSum.single(self.n_qubits, self.readout_qubits[0])
        return PauliSum.z_mean(self.n_qubits, self.readout_qubits)

    def readout(self, psi: torch.Tensor) -> torch.Tensor:
        if len(self.readout_qubits) == 1:
            return sv.expval_z(psi, self.readout_qubits[0])
        return sv.expval_z_mean(psi, self.readout_qubits)

    def encode(self, psi: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return sv.apply_gates(psi, encoding_gates(self.cfg.encoding, x, self.n_qubits))

    def state(self, x: torch.Tensor, upto_stage: int | None = None) -> torch.Tensor:
        x = torch.as_tensor(x, dtype=self.cfg.torch_dtype, device=self.device)
        psi = sv.zero_state(self.n_qubits, x.shape[0], self.device, self.cfg.complex_dtype)
        last = len(self.stages) if upto_stage is None else upto_stage + 1
        enc = self.cfg.encoding
        if enc.kind == "angle_reupload":
            for l in range(enc.reupload_layers):
                psi = self.encode(psi, x)
                psi = sv.apply_gates(psi, self.conv_layer_gates(0, l))
            psi = sv.apply_gates(psi, self.pool_layer_gates(0))
            start = 1
        else:
            psi = self.encode(psi, x)
            start = 0
        for t in range(start, last):
            psi = sv.apply_gates(psi, self.stage_gates(t))
        return psi

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.readout(self.state(x))

    def unitary(self) -> torch.Tensor:
        if self.n_qubits > 14:
            raise ValueError("dense unitary only for n <= 14")
        return sv.circuit_unitary(self.gates(), self.n_qubits, self.device, self.cfg.complex_dtype)

    def heisenberg_observable(self, max_weight: int | None = None, upto_stage: int | None = None):
        from ..spectral.heisenberg import heisenberg_propagate

        return heisenberg_propagate(
            self.readout_paulisum(), self.gates_numpy(upto_stage), max_weight=max_weight
        )


def make_qcnn(cfg: QCNNConfig | dict, seed: int = 0, device=None) -> QCNN:
    if isinstance(cfg, dict):
        cfg = QCNNConfig.from_dict(cfg)
    return QCNN(cfg, seed=seed, device=device)
