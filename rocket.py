import argparse
import csv
from pathlib import Path

import numpy as np
import run_ucr as r
import torch
from sklearn.linear_model import RidgeClassifierCV

HERE = Path(__file__).resolve().parent


def raw(name, cap=r.CAP):
    keep = r.segment_means
    try:
        r.segment_means = lambda a, n: a
        xa, ya, xb, yb, _ = r.load(name, 0, cap)
    finally:
        r.segment_means = keep
    f = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-8)
    return f(xa), ya, f(xb), yb


def kernels(L, m, rng):
    ks = {}
    for i in range(m):
        k = int(rng.choice([7, 9, 11]))
        w = rng.normal(size=k)
        dil = int(2 ** rng.uniform(0, np.log2((L - 1) / (k - 1))))
        pad = int(rng.integers(2)) * ((k - 1) * dil // 2)
        ks.setdefault((k, dil, pad), []).append((w - w.mean(), rng.uniform(-1, 1), i))
    return ks


def transform(x, ks, m):
    out = np.empty((len(x), 2 * m), np.float32)
    x = torch.as_tensor(x, dtype=torch.float32)[:, None]
    for (k, dil, pad), v in ks.items():
        W = torch.as_tensor(np.stack([a for a, _, _ in v]), dtype=torch.float32)[:, None]
        b = torch.as_tensor([c for _, c, _ in v], dtype=torch.float32)
        idx = np.array([i for _, _, i in v])
        for s in range(0, len(x), 128):
            h = torch.nn.functional.conv1d(x[s : s + 128], W, b, padding=pad, dilation=dil)
            out[s : s + 128, 2 * idx] = (h > 0).float().mean(2).numpy()
            out[s : s + 128, 2 * idx + 1] = h.amax(2).numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(1)
    rows = []
    for j, name in enumerate(r.dataset_list()):
        if j % a.shards != a.shard:
            continue
        xa, ya, xb, yb = raw(name)
        for s in range(a.seeds):
            ks = kernels(xa.shape[1], a.kernels, np.random.default_rng(1000 + s))
            Fa, Fb = transform(xa, ks, a.kernels), transform(xb, ks, a.kernels)
            mu, sd = Fa.mean(0), Fa.std(0) + 1e-8
            c = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)).fit((Fa - mu) / sd, ya)
            rows.append(dict(name=name, seed=s, length=xa.shape[1], kernels=a.kernels, acc=float((c.predict((Fb - mu) / sd) == yb).mean())))
        print(name, [round(q["acc"], 3) for q in rows[-a.seeds :]], flush=True)
    with open(HERE / f"results/rocket_{a.shard}.csv", "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
