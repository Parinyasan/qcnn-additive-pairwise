import argparse
import csv
from pathlib import Path

import numpy as np
import spectrum as sp
from analyze_ucr import cv_ridge
from order_models import order_features

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--m", type=int, default=1000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    a = ap.parse_args()
    rows = []
    W = sp.orders(12)
    for j, d in enumerate(sorted(p for p in (HERE / "results/n12").iterdir() if p.is_dir())):
        if j % a.shards != a.shard:
            continue
        z = np.load(d / "data.npz")
        xa, xb = z["xa"], z["xb"][: a.m]
        rng = np.random.default_rng(7)
        col = lambda m: np.stack([rng.choice(xa[:, i], m) for i in range(xa.shape[1])], 1)
        P = {"data": (xa, xb), "independent": (col(4 * a.m), col(a.m))}
        F = {k: {o: (order_features(u, o), order_features(v, o)) for o in (1, 2)} for k, (u, v) in P.items()}
        for seed in range(a.seeds):
            r = np.load(d / f"qcnn_s{seed}.npz")
            for when in ("init", "final"):
                c = sp.live_tensor(sp.model_of(r["params_init" if when == "init" else "params"], 12, seed))
                e = sp.energies(c, W)[1:]
                for o in (1, 2):
                    rows.append(dict(name=d.name, seed=seed, when=when, inputs="uniform", order=o, r2=float(e[:o].sum() / e.sum()), sd=float(e.sum() ** 0.5)))
                for k, (u, v) in P.items():
                    fu, fv = sp.evaluate(c, u), sp.evaluate(c, v)
                    s, m = fu.std(), fu.mean()
                    for o in (1, 2):
                        g, _ = cv_ridge(F[k][o][0], (fu - m) / s, F[k][o][1], "mse")
                        rows.append(dict(name=d.name, seed=seed, when=when, inputs=k, order=o, r2=1 - float(((g * s + m - fv) ** 2).mean() / fv.var()), sd=float(fv.std())))
        print(d.name, flush=True)
    with open(HERE / f"results/mechanism_{a.shard}.csv", "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
