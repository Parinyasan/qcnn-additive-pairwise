import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
TAG = sys.argv[1] if len(sys.argv) > 1 else "n12"


def holm(p):
    o = np.argsort(p)
    out, m = np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        m = max(m, min(1.0, (len(p) - r) * p[i]))
        out[i] = m
    return out


def paired(a, b):
    d = (a - b).dropna()
    nz = d[d.abs() > 1e-12]
    p = wilcoxon(nz).pvalue if len(nz) else 1.0
    return dict(n=len(d), median=float(d.median()), mean=float(d.mean()), wins=int((d > 1e-12).sum()), losses=int((d < -1e-12).sum()), p=float(p))


def main():
    R = pd.read_csv(HERE / f"results/replacement_{TAG}.csv")
    B = pd.read_csv(HERE / f"results/baselines_{TAG}.csv")
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    acc = B.pivot_table(index="name", columns="model", values="acc", aggfunc="mean")
    ba = B.pivot_table(index="name", columns="model", values="bacc", aggfunc="mean")
    sd = B.pivot_table(index="name", columns="model", values="acc", aggfunc="std")
    acc["majority"] = B.groupby("name").majority.first()
    print("ACCURACY\n", acc.round(3).to_string())
    print("mean accuracy", acc.mean().round(3).to_dict())
    print("mean balanced accuracy", ba.mean().round(3).to_dict())
    print("mean rank", acc.drop(columns="majority").rank(axis=1, ascending=False).mean().round(2).to_dict())
    ok = ba.index[ba.qcnn > 0.55]
    print("informative sets (QCNN balanced accuracy > 0.55):", len(ok), list(ok))
    print("constant test decisions, share of runs\n", R[R.surrogate == 1].groupby("teacher").teacher_const.mean().round(3).to_dict())
    K = R.copy()
    K.loc[K.teacher_const == 1, ["kappa", "r2"]] = np.nan
    K["d_acc"] = K.acc_surrogate - K.acc_teacher
    M = K.groupby(["name", "teacher", "surrogate"])[["r2", "agree", "kappa", "d_acc", "acc_teacher", "acc_surrogate"]].mean()
    out = {}
    for label, sel in (("all", acc.index), ("informative", ok)):
        Q = M[M.index.get_level_values(0).isin(sel)]
        print(f"\nREPLACEMENT, medians over {label} sets")
        print(Q.groupby(["teacher", "surrogate"]).median().round(3).to_string())
        out[label] = Q.groupby(["teacher", "surrogate"]).median().round(4).reset_index().to_dict("records")
        print("lower quartile\n", Q.groupby(["teacher", "surrogate"])[["r2", "agree", "kappa"]].quantile(0.25).round(3).to_string())
    print("\nPER SET, QCNN teacher\n", M.xs("qcnn", level=1).unstack().round(3).to_string())
    tests = []
    have = [m for m in ("wide", "mlp", "svm", "cnn") if m in acc]
    for m in ["additive", "pairwise", "svm"] + [m for m in ("wide", "cnn", "mlp") if m in acc]:
        tests.append(dict(test=f"acc qcnn - {m}", **paired(acc.qcnn, acc[m])))
    for v in ("r2", "kappa"):
        for t in have:
            for k in (1, 2):
                a, b = M[v].xs(("qcnn", k), level=(1, 2)), M[v].xs((t, k), level=(1, 2))
                tests.append(dict(test=f"{v} order {k}: qcnn - {t}", **paired(a, b)))
    T = pd.DataFrame(tests)
    prim = T.test.str.startswith("acc") | (T.test == "r2 order 1: qcnn - wide")
    T["primary"] = prim
    T.loc[prim, "p_holm"] = holm(T.p[prim].values)
    T.loc[~prim, "p_holm"] = holm(T.p[~prim].values)
    print("\nTESTS\n", T.round(5).to_string())
    T.to_csv(HERE / f"results/tests_{TAG}.csv", index=False)
    acc.round(5).to_csv(HERE / f"results/accuracy_{TAG}.csv")
    sd.round(5).to_csv(HERE / f"results/accuracy_sd_{TAG}.csv")
    M.round(5).to_csv(HERE / f"results/replacement_means_{TAG}.csv")
    json.dump(dict(informative=list(ok), medians=out), open(HERE / f"results/summary_{TAG}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
