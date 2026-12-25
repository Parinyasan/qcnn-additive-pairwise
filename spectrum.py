import argparse
import csv
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent

from fastqcnn import FastQCNN

from qcnnspec.circuits.qcnn import QCNN, QCNNConfig
from qcnnspec.surrogates.pauli_surrogate import TruncatedPauliSurrogate

P = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def ptm(U):
    S = np.einsum("aij,bkl->abikjl", P, P).reshape(16, 4, 4)
    H = np.einsum("ij,ajk,kl->ail", U.conj().T, S, U)
    return np.einsum("bij,aji->ba", S, H).real / 4


def live_tensor(model):
    n = model.n_qubits
    h = n // 2
    f = FastQCNN(model)
    with torch.no_grad():
        O = f.coarse_observable().numpy()
        T = ptm(model.conv_layer_gates(0)[0][0].numpy())
    t = O.reshape((2,) * (2 * h))
    t = t.transpose([i for q in range(h) for i in (q, h + q)]).reshape((4,) * h)
    B = P.conj().reshape(4, 4) / 2
    for q in range(h):
        t = np.moveaxis(np.tensordot(B, t, (1, q)), 0, q)
    t = np.ascontiguousarray(t.real)
    first = f.kept[0] == 0
    assert first
    E = T[:, :4].reshape(4, 4, 4) if not first else T.reshape(4, 4, 4, 4)[:, :, 0, :]
    t = np.moveaxis(t, 0, -1)
    for _ in range(h):
        t = np.tensordot(t, E, (0, 2))
    t = np.moveaxis(t, -1, 0)
    A = T.reshape(4, 4, 4, 4)[[0, 2, 3]][:, [0, 2, 3]]
    for _ in range(h):
        t = np.tensordot(t, A, ((0, 1), (2, 3)))
    return t


def features(x):
    return np.stack([np.ones_like(x), -np.sin(x), np.cos(x)], 2)


def evaluate(c, x):
    phi = features(np.asarray(x, float))
    v = np.tensordot(phi[:, 0], c, (1, 0))
    for q in range(1, x.shape[1]):
        v = np.einsum("ba,ba...->b...", phi[:, q], v)
    return v


def orders(n):
    a = np.array([0, 1, 1])
    w = np.zeros((3,) * n, int)
    for q in range(n):
        w = w + a.reshape([3 if i == q else 1 for i in range(n)])
    return w


def energies(c, w):
    e = np.bincount(w.ravel(), (c**2).ravel(), w.ndim + 1)
    return e * 0.5 ** np.arange(w.ndim + 1)


def model_of(vec, n, seed):
    m = QCNN(QCNNConfig(n_qubits=n, dtype="float64"), seed=seed)
    m.set_parameter_vector(vec)
    return m


def kappa(a, b):
    po, pe = (a == b).mean(), a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return 1.0 if pe == 1 else float((po - pe) / (1 - pe))


def compare(v, f, s, b):
    d, t = s * v + b > 0, s * f + b > 0
    return dict(r2=1 - float(((v - f) ** 2).mean() / f.var()), agree=float((d == t).mean()), kappa=kappa(d, t), const=int(t.min() == t.max()))


def save(path, rows):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as h:
        q = csv.DictWriter(h, fieldnames=list(rows[0]))
        q.writeheader()
        q.writerows(rows)
    tmp.replace(path)


def one(d, seed, w, trunc):
    S, R = [], []
    xb = np.load(d / "data.npz")["xb"][:1000]
    r = np.load(d / f"qcnn_s{seed}.npz")
    s, b = r["head"]
    for when in ("init", "final"):
        m = model_of(r["params_init" if when == "init" else "params"], 12, seed)
        c = live_tensor(m)
        e = energies(c, w)
        S.append(dict(name=d.name, seed=seed, when=when, variance=float(e[1:].sum()), **{f"E{k}": float(e[k]) for k in range(1, 13)}))
    f = evaluate(c, xb)
    z = (r["zb"][:1000] - b) / s
    assert np.abs(z - f).max() < 2e-3, (d.name, seed, np.abs(z - f).max())
    for k in (1, 2, 3, 4):
        R.append(dict(name=d.name, seed=seed, method="projection", level=k, **compare(evaluate(np.where(w <= k, c, 0), xb), f, s, b)))
    if seed < trunc:
        for q in (2, 3, 4, 5, 6):
            v = np.asarray(TruncatedPauliSurrogate(m, max_weight=q).predict(xb), float)
            R.append(dict(name=d.name, seed=seed, method="truncation", level=q, **compare(v, f, s, b)))
    return S, R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--trunc", type=int, default=3)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    root = HERE / "results/n12"
    parts = root.parent / "spectrum_parts"
    parts.mkdir(exist_ok=True)
    jobs = [(d, seed) for seed in range(a.seeds) for d in sorted(p for p in root.iterdir() if p.is_dir())]
    if a.merge:
        for nm in ("spectrum", "truncation"):
            for i in (0, 1):
                rows = []
                for d in sorted({t[0] for t in jobs})[i::2]:
                    for seed in range(a.seeds):
                        with open(parts / f"{nm}_{d.name}_{seed}.csv", newline="") as h:
                            rows += list(csv.DictReader(h))
                save(root.parent / f"{nm}_n12_{i}.csv", rows)
                print(nm, i, len(rows))
        return
    w = orders(12)
    for j, (d, seed) in enumerate(jobs):
        if j % a.shards != a.shard or (parts / f"truncation_{d.name}_{seed}.csv").exists():
            continue
        S, R = one(d, seed, w, a.trunc)
        save(parts / f"spectrum_{d.name}_{seed}.csv", S)
        save(parts / f"truncation_{d.name}_{seed}.csv", R)
        print(d.name, seed, flush=True)


if __name__ == "__main__":
    main()
