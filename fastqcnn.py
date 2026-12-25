import numpy as np
import torch
from torch import nn

from qcnnspec.circuits.encodings import encoding_gates
from qcnnspec.sim import statevector as sv


class FastQCNN(nn.Module):
    def __init__(self, base):
        super().__init__()
        c = base.cfg
        n = c.n_qubits
        assert c.pooling == "trace" and c.conv_reps == 1 and c.share_gates and c.share_sublayers
        assert n % 4 == 0 and c.periodic and c.encoding.kind == "angle"
        st = base.stages[0]
        assert [tuple(p) for p in st.conv_pairs[0]] == [(2 * j, 2 * j + 1) for j in range(n // 2)]
        assert sorted(tuple(p) for p in st.conv_pairs[1]) == sorted(
            [(2 * j + 1, (2 * j + 2) % n) for j in range(n // 2)]
        )
        self.base, self.n = base, n
        self.kept = sorted(base.stages[1].active)
        assert self.kept == list(range(self.kept[0], n, 2))
        self.pos = {q: i for i, q in enumerate(self.kept)}

    def coarse_observable(self):
        m = self.n // 2
        gates = []
        for t in range(1, len(self.base.stages)):
            gates += [(U, tuple(self.pos[q] for q in qs)) for U, qs in self.base.stage_gates(t)]
        eye = sv.basis_states(m, self.base.device, self.base.cfg.complex_dtype)
        U = sv.apply_gates(eye, gates).reshape(2**m, 2**m).T
        r = self.pos[self.base.readout_qubits[0]]
        idx = torch.arange(2**m, device=U.device)
        sign = 1.0 - 2.0 * ((idx >> (m - 1 - r)) & 1).to(self.base.cfg.torch_dtype)
        return U.conj().T @ (sign[:, None].to(U.dtype) * U)

    def forward(self, x):
        b, n, h = self.base, self.n, self.n // 2
        x = torch.as_tensor(x, dtype=b.cfg.torch_dtype)
        B = x.shape[0]
        U = b.conv_layer_gates(0)[0][0]
        q = torch.stack([g[..., :, 0] for g in self._enc(x)], 1).to(U.dtype)
        pair = torch.einsum("bja,bjc->bjac", q[:, 0::2], q[:, 1::2]).reshape(B, h, 4) @ U.T
        left = _kron([pair[:, j] for j in range(h // 2)])
        right = _kron([pair[:, j] for j in range(h // 2, h)])
        L = left.reshape(B, 2, -1)
        R = right.reshape(B, 2, -1)
        psi = torch.einsum("bpu,bqv->buqvp", L, R)
        d = 2**h
        psi = psi.reshape(B, d, d)
        K = U
        for _ in range(h // 2 - 1):
            K = torch.kron(K, U)
        psi = K @ psi @ K.T
        t = psi.reshape((B,) + (2,) * n)
        order = [(i + 1) % n for i in range(n)]
        where = {q: i + 1 for i, q in enumerate(order)}
        kept = [where[q] for q in self.kept]
        rest = [where[q] for q in range(n) if q not in self.pos]
        t = t.permute([0] + kept + rest).reshape(B, d, d)
        O = self.coarse_observable()
        return (t.conj() * (O @ t)).sum((1, 2)).real

    def _enc(self, x):
        gs = encoding_gates(self.base.cfg.encoding, x, self.n)
        out = [None] * self.n
        for G, qs in gs:
            assert len(qs) == 1 and out[qs[0]] is None
            out[qs[0]] = G
        return out


def _kron(vs):
    a = vs[0]
    for v in vs[1:]:
        a = (a[:, :, None] * v[:, None, :]).reshape(a.shape[0], -1)
    return a


if __name__ == "__main__":
    import time

    from qcnnspec.circuits.qcnn import QCNN, QCNNConfig

    torch.set_num_threads(2)
    for n, dt in ((8, "float64"), (12, "float64"), (16, "float64")):
        err = []
        for s in range(3 if n < 16 else 1):
            m = QCNN(QCNNConfig(n_qubits=n, dtype=dt), seed=s)
            f = FastQCNN(m)
            x = torch.as_tensor(np.random.default_rng(s).uniform(-3, 3, (4, n)))
            w = torch.randn(4, dtype=torch.float64)
            ga = torch.autograd.grad((w * m(x)).sum(), list(m.conv_params))
            gb = torch.autograd.grad((w * f(x)).sum(), list(m.conv_params))
            err.append((float((m(x) - f(x)).abs().max()), max(float((a - b).abs().max()) for a, b in zip(ga, gb))))
        print(n, "max |f diff|, max |grad diff|", np.max(err, 0))
    for n in (12, 16):
        m = QCNN(QCNNConfig(n_qubits=n), seed=0)
        f = FastQCNN(m)
        x = torch.rand(32, n)
        for name, g in (("old", m), ("fast", f)):
            k = 5 if n == 12 else 2
            t0 = time.time()
            for _ in range(k):
                m.zero_grad()
                g(x).sum().backward()
            print(n, name, "s per step, batch 32:", round((time.time() - t0) / k, 3))
