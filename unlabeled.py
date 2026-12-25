import csv
import sys
from pathlib import Path

import numpy as np
from analyze_ucr import cv_ridge, kappa
from order_models import order_features

HERE = Path(__file__).resolve().parent
rows = []
OUT = sys.argv[1] if sys.argv[1].endswith(".csv") else "unlabeled.csv"
for tag in [t for t in sys.argv[1:] if not t.endswith(".csv")]:
    for d in sorted((HERE / "results" / tag).iterdir()):
        z = np.load(d / "data.npz")
        xa, xb = z["xa"], z["xb"]
        if len(xb) < 800:
            continue
        p = np.random.default_rng(5).permutation(len(xb))
        u, v = p[: len(p) // 2][:2000], p[len(p) // 2 :]
        FA = {k: order_features(xa, k) for k in (1, 2)}
        FB = {k: order_features(xb, k) for k in (1, 2)}
        for kind in ("qcnn", "wide", "mlp"):
            for seed in range(3):
                r = np.load(d / f"{kind}_s{seed}.npz")
                za, zb = r["za"], r["zb"]
                for k in (1, 2):
                    for src in ("train", "train+unlabeled"):
                        F, t = (FA[k], za) if src == "train" else (np.r_[FA[k], FB[k][u]], np.r_[za, zb[u]])
                        s, m = t.std(), t.mean()
                        if s < 1e-9:
                            continue
                        g = cv_ridge(F, (t - m) / s, FB[k][v], "mse")[0] * s + m
                        a, b = g > 0, zb[v] > 0
                        rows.append(dict(tag=tag, name=d.name, teacher=kind, seed=seed, order=k, fit=src, n_fit=len(t), r2=1 - float(((g - zb[v]) ** 2).mean() / zb[v].var()), agree=float((a == b).mean()), kappa=kappa(a, b)))
with open(HERE / "results" / OUT, "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
