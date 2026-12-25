import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent

from order_models import RidgePath, order_features

LAM = 10.0 ** np.arange(-4, 4.01, 0.5)


def folds(m, k=5):
    p = np.random.default_rng(2026).permutation(m)
    return [np.sort(p[i::k]) for i in range(k)]


def cv_ridge(F, t, Fe, score):
    tot = np.zeros(len(LAM))
    m = len(t)
    for v in folds(m):
        tr = np.setdiff1d(np.arange(m), v)
        p = RidgePath(F[tr], t[tr]).predict(F[v], LAM)
        tot += ((p - t[v][:, None]) ** 2).sum(0) if score == "mse" else -((p > 0) == (t[v] > 0)[:, None]).sum(0)
    i = int(np.flatnonzero(np.isclose(tot, tot.min(), atol=1e-12)).max())
    return RidgePath(F, t).predict(Fe, [LAM[i]])[:, 0], float(LAM[i])


def kappa(a, b):
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def bacc(z, y):
    d = z > 0
    return 0.5 * (float(d[y == 1].mean()) + float((~d[y == 0]).mean()))


def replace_rows(base, za, zb, yb, FA, FB):
    out = []
    va, vb = za.std(), zb.var()
    for k in (1, 2):
        s, lam = cv_ridge(FA[k], (za - za.mean()) / max(va, 1e-12), FB[k], "mse")
        s = s * va + za.mean()
        d, t = s > 0, zb > 0
        out.append(dict(base, surrogate=k, lam=lam, n_coef=FA[k].shape[1],
                        r2=1 - float(((s - zb) ** 2).mean()) / max(vb, 1e-300),
                        agree=float((d == t).mean()), kappa=kappa(d, t),
                        teacher_const=int(t.min() == t.max()),
                        acc_teacher=float((t == (yb == 1)).mean()), acc_surrogate=float((d == (yb == 1)).mean()),
                        bacc_teacher=bacc(zb, yb), bacc_surrogate=bacc(s, yb)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(HERE / "results/n12"))
    a = ap.parse_args()
    root = Path(a.dir)
    rep, base = [], []
    for d in sorted(p for p in root.iterdir() if (p / "data.npz").exists()):
        z = np.load(d / "data.npz")
        xa, ya, xb, yb = (z[k] for k in ("xa", "ya", "xb", "yb"))
        FA = {k: order_features(xa, k) for k in (1, 2)}
        FB = {k: order_features(xb, k) for k in (1, 2)}
        info = dict(name=d.name, n_train=len(ya), n_test=len(yb), majority=float(max(yb.mean(), 1 - yb.mean())))
        t = 2.0 * ya - 1
        for k, nm in ((1, "additive"), (2, "pairwise")):
            s, lam = cv_ridge(FA[k], t, FB[k], "acc")
            base.append(dict(info, model=nm, seed=0, acc=float(((s > 0) == (yb == 1)).mean()), bacc=bacc(s, yb), par=lam, n_params=FA[k].shape[1]))
        X, Xe = FA[1][:, :-1], FB[1][:, :-1]
        g = GridSearchCV(SVC(kernel="rbf"), {"C": [0.1, 1, 10, 100], "gamma": [0.01, 0.03, 0.1, 0.3, 1.0]}, cv=StratifiedKFold(5, shuffle=True, random_state=2026))
        g.fit(X, ya)
        za, zb = g.decision_function(X), g.decision_function(Xe)
        base.append(dict(info, model="svm", seed=0, acc=float(((zb > 0) == (yb == 1)).mean()), bacc=bacc(zb, yb), par=json.dumps(g.best_params_).replace(",", ";"), n_params=int(g.best_estimator_.n_support_.sum())))
        rep += replace_rows(dict(info, teacher="svm", seed=0), za, zb, yb, FA, FB)
        for f in sorted(d.glob("*_s*.npz")):
            r = np.load(f)
            m = json.loads(str(r["meta"]))
            za, zb = r["za"], r["zb"]
            base.append(dict(info, model=m["kind"], seed=m["seed"], acc=float(((zb > 0) == (yb == 1)).mean()), bacc=bacc(zb, yb), par=m["lr"], n_params=m["n_params"]))
            rep += replace_rows(dict(info, teacher=m["kind"], seed=m["seed"]), za, zb, yb, FA, FB)
        print(d.name, "done", flush=True)
    for nm, rows in (("replacement", rep), ("baselines", base)):
        with open(root.parent / f"{nm}_{root.name}.csv", "w", newline="") as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
