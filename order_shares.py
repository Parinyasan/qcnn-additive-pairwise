import argparse
import csv
from pathlib import Path

import numpy as np
import spectrum as sp

HERE = Path(__file__).resolve().parent


def marginal_energies(c, x, w):
    v = np.zeros(x.shape[1])
    for i in range(x.shape[1]):
        a = np.stack([-np.sin(x[:, i]), np.cos(x[:, i])])
        m = a.mean(1)
        S = (a - m[:, None]) @ (a - m[:, None]).T / a.shape[1]
        lam, U = np.linalg.eigh(S)
        r = U * np.sqrt(np.clip(lam, 0, None))
        M = np.zeros((3, 3))
        M[0, 0] = 1
        M[0, 1:] = m
        M[1:, 1:] = r.T
        c = np.moveaxis(np.tensordot(M, c, (1, i)), 0, i)
        v[i] = np.trace(S)
    return np.bincount(w.ravel(), (c**2).ravel(), w.ndim + 1), v


def elementary(v):
    e = np.zeros(len(v) + 1)
    e[0] = 1
    for a in v:
        e[1:] = e[1:] + a * e[:-1]
    return e


def check():
    rng = np.random.default_rng(0)
    n = 4
    c = rng.normal(size=(3,) * n)
    vals = rng.uniform(-2, 2, (3, n))
    e, _ = marginal_energies(c, vals, sp.orders(n))
    g = np.stack([k.ravel() for k in np.meshgrid(*[np.arange(3)] * n, indexing="ij")], 1)
    f = sp.evaluate(c, vals[g, np.arange(n)]).reshape((3,) * n)
    out = np.zeros(n + 1)
    for s in range(2**n):
        h = f
        for i in range(n):
            m = h.mean(i, keepdims=True)
            h = h - m if s >> i & 1 else np.broadcast_to(m, h.shape)
        out[bin(s).count("1")] += (h**2).mean()
    assert np.allclose(out, e, rtol=1e-12, atol=1e-13), (out, e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["quarter", "half", "n12", "rank", "long"])
    ap.add_argument("--out", default="order_shares.csv")
    a = ap.parse_args()
    check()
    W = sp.orders(12)
    rows = []
    for tag in a.dirs:
        for d in sorted(p for p in (HERE / "results" / tag).iterdir() if p.is_dir()):
            x = np.load(d / "data.npz")["xa"]
            for f in sorted(d.glob("qcnn_s*.npz")):
                seed = int(f.stem[6:])
                r = np.load(f)
                for when in ("init", "final"):
                    c = sp.live_tensor(sp.model_of(r["params_init" if when == "init" else "params"], 12, seed))
                    e, v = marginal_energies(c, x, W)
                    b = elementary(v)
                    assert (e <= b * (1 + 1e-9) + 1e-12).all()
                    rows.append(dict(setting=tag, name=d.name, seed=seed, when=when, variance=float(e[1:].sum()), vmean=float(v.mean()), **{f"E{k}": float(e[k]) for k in range(1, 13)}, **{f"B{k}": float(b[k]) for k in range(1, 5)}))
            print(tag, d.name, flush=True)
    with open(HERE / "results" / a.out, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
