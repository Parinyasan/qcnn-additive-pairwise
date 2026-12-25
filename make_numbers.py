import json
import os
import re
import sys
import warnings
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

try:
    import psutil

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except (ImportError, AttributeError):
    pass

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE / "paper"
CTRL = HERE / "control/summary_accuracy.csv"

NET = ["qcnn", "mlp", "wide", "cnn"]
CODE = dict(qcnn="Q", mlp="Tanh", wide="Wide", cnn="Cnn", svm="Svm", additive="Add", pairwise="Pair")
LONGNAME = dict(qcnn="QCNN", mlp="Tanh network", wide="Wide CNN", cnn="Matched CNN", svm="RBF SVM",
                additive="Additive model", pairwise="Pairwise model", rocket="ROCKET")
SUR = {1: "Add", 2: "Pair"}
WORD = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six"}
VARIANTS = dict(quarter="Quarter", half="Half", rank="Rank", long="Long", n16="Sixteen")
TUNED = dict(tuned_quarter="TunedQuarter", tuned_half="TunedHalf", tuned_n12="TunedMain", tuned_rank="TunedRank")
RANGES = ["quarter", "half", "n12", "rank"]
WHAT = dict(quarter="largest training angle pi/4", half="largest training angle pi/2", n12="main setting, largest training angle pi",
            rank="angles spread evenly over the circle", long="1600 training steps", n16="16 inputs")
WHAT.update({t: WHAT[t[6:]] + ", learning rate chosen again, 1600 steps" for t in TUNED})
PARTS = ["DistalPhalanxOutlineCorrect", "MiddlePhalanxOutlineCorrect", "ProximalPhalanxOutlineCorrect"]
WHOLE, TWINS = "PhalangesOutlinesCorrect", ["GunPointAgeSpan", "GunPointMaleVersusFemale"]
N_SETS = 23
SUFFIX = dict(n12="", **VARIANTS, **TUNED)
SHARED = ("quarter", "half", "n12", "rank", "long", *TUNED)
SWEEPS = (("", {t: SUFFIX[t] for t in RANGES}), ("Tuned", TUNED))

ROWS = []


def put(name, value, source, how):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    assert name not in {r[0] for r in ROWS}, name
    ROWS.append((name, value, source, how))


def dec(x, d=3):
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = f"{0:.{d}f}"
    return rf"\ensuremath{{{s}}}" if s.startswith("-") else s


def pval(p):
    if p >= 0.01:
        return f"{min(p, 1):.3f}"
    if p >= 0.001:
        return f"{p:.4f}"
    m, e = f"{p:.1e}".split("e")
    return rf"\ensuremath{{{m}\times10^{{{int(e)}}}}}"


def cell(x, d=3):
    if x is None or not np.isfinite(x):
        return "--"
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = f"{0:.{d}f}"
    return f"${s}$" if s.startswith("-") else s


PENDING = None


def units(d, how):
    d = d.dropna()
    if how == 23:
        return d
    drop, groups = {21: ([WHOLE], [TWINS]), 19: (PARTS, [TWINS]), 17: ([], [PARTS + [WHOLE], TWINS + ["GunPoint"], ["FordA", "FordB"]])}[how]
    d = d.drop(drop, errors="ignore")
    for g in groups:
        v = d.reindex(g).dropna()
        d = d.drop(v.index)
        if len(v):
            d[g[0] + " family"] = v.mean()
    return d


def signed_rank(d):
    d = d[d.abs() > 1e-12]
    return float(wilcoxon(d).pvalue) if len(d) else 1.0


def holm(p):
    p = np.asarray(p)
    out, m = np.empty(len(p)), 0.0
    for r, i in enumerate(np.argsort(p)):
        m = max(m, min(1.0, (len(p) - r) * p[i]))
        out[i] = m
    return out


UNITP = {}


def unit_tests(tag, suffix, M, A):
    models = [m for m in ("additive", "pairwise", "svm", "wide", "cnn", "mlp") if A is None and m != "cnn" or A is not None and m in A]
    others = [m for m in ("wide", "mlp", "svm", "cnn") if m in models]
    prim = [(f"AccQvs{CODE[m]}", None if A is None else A.qcnn - A[m]) for m in models]
    prim += [("RtwoAddQvsWide", None if M is None else M.r2["qcnn", 1] - M.r2["wide", 1])]
    sec = [(f"{lab}{s}Qvs{CODE[t]}", None if M is None else M[v]["qcnn", k] - M[v][t, k]) for v, lab in (("r2", "Rtwo"), ("kappa", "Kappa")) for t in others for k, s in SUR.items() if (v, t, k) != ("r2", "wide", 1)]
    src = f"results/baselines_{tag}.csv; results/replacement_{tag}.csv"
    for how, pre in ((23, None), (21, "pUnits"), (19, "pParts"), (17, "pFamilies")):
        for fam, lab in ((prim, "primary"), (sec, "secondary")):
            p = [np.nan] * len(fam) if A is None else holm([signed_rank(units(d, how)) for _, d in fam])
            for (name, d), q in zip(fam, p):
                if pre is None:
                    UNITP[(tag, 23, name)] = q
                    continue
                UNITP[(tag, how, name)] = q
                if how < 21 and not name.startswith("AccQvs"):
                    continue
                put(f"{pre}{name}{suffix}", PENDING if A is None else pval(q), src, f"{name}: two-sided Wilcoxon signed-rank test on {how} units that do not share series, Holm over the {lab} family of {len(fam)}; {WHAT[tag]}")


def read(pattern, names=N_SETS):
    files = sorted(RES.glob(pattern))
    if not files:
        return None
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return d if d["name"].nunique() == names else None


def order_shares():
    f = [RES / "order_shares.csv"] + [RES / f"tuned_order_shares_{t}.csv" for t in RANGES]
    if not all(q.exists() for q in f):
        return None
    d = pd.concat([pd.read_csv(q) for q in f], ignore_index=True)
    if set(d.setting) != set(SHARED) or (d.groupby("setting").name.nunique() != N_SETS).any():
        return None
    assert not d.duplicated(["setting", "name", "seed", "when"]).any()
    E = d[[f"E{k}" for k in range(1, 13)]].to_numpy()
    assert np.allclose(E.sum(1), d.variance, rtol=1e-9)
    for k in range(1, 5):
        d[f"p{k}"] = E[:, k - 1] / E.sum(1)
        d[f"c{k}"] = E[:, :k].sum(1) / E.sum(1)
    d["p5"] = E[:, 4:].sum(1) / E.sum(1)
    return d


def seed_means(R):
    K = R.copy()
    K["agree_nc"] = K.agree.where(K.teacher_const == 0)
    K.loc[K.teacher_const == 1, ["kappa", "r2"]] = np.nan
    K["d_acc"] = K.acc_surrogate - K.acc_teacher
    return K.groupby(["teacher", "surrogate", "name"])[["r2", "agree", "agree_nc", "kappa", "d_acc"]].mean()


def replacement(M, src, teachers, suffix="", sets=None, full=True):
    where = "all data sets" if sets is None else "data sets with QCNN balanced accuracy above 0.55"
    for t in teachers:
        for k, s in SUR.items():
            if M is None:
                m = None
            else:
                m = M.loc[(t, k)]
                m = m if sets is None else m[m.index.isin(sets)]
            for v, lab in (("r2", "Rtwo"), ("agree", "Agree"), ("kappa", "Kappa")):
                how = f"{{}} over {where} of the seed-mean {v} on test inputs, teacher {t}, surrogate order {k}"
                how += "" if v == "agree" else "; runs with constant decisions left out"
                c = CODE[t] + s + suffix
                put(f"med{lab}{c}", PENDING if m is None else dec(m[v].median()), src, how.format("median"))
                if full:
                    put(f"lq{lab}{c}", PENDING if m is None else dec(m[v].quantile(0.25)), src, how.format("lower quartile"))
                    put(f"uq{lab}{c}", PENDING if m is None else dec(m[v].quantile(0.75)), src, how.format("upper quartile"))


def main_replacement(M, R, B):
    src = "results/replacement_n12.csv"
    replacement(M, src, NET + ["svm"])
    ba = B.pivot_table(index="name", columns="model", values="bacc", aggfunc="mean")
    ok = list(ba.index[ba.qcnn > 0.55])
    put("nInformative", str(len(ok)), "results/baselines_n12.csv", "data sets with mean balanced test accuracy of the QCNN above 0.55")
    replacement(M, src, NET + ["svm"], "Inf", ok, full=False)
    strict = list(ba.index[ba.qcnn > 0.65])
    put("nStrict", str(len(strict)), "results/baselines_n12.csv", "data sets with mean balanced test accuracy of the QCNN above 0.65 (added later)")
    for k, s in SUR.items():
        put(f"medRtwoQ{s}Strict", dec(M.loc[("qcnn", k)].r2.reindex(strict).median()), src, f"median over the data sets with QCNN balanced accuracy above 0.65 of the seed-mean r2, surrogate order {k}")
    near = (B[B.model == "qcnn"].groupby("name").acc.mean() - B.groupby("name").majority.first()) < 0.05
    put("nNearLarger", str(int(near.sum())), "results/baselines_n12.csv", "data sets where the seed-mean accuracy of the QCNN is less than 5 percentage points above the share of the larger class")
    for t in NET + ["svm"]:
        r = R[(R.teacher == t) & (R.surrogate == 1)]
        put(f"constShare{CODE[t]}", dec(100 * r.teacher_const.mean(), 1), src, f"percent of the {len(r)} {t} runs with constant test decisions")
        put(f"constRuns{CODE[t]}", str(int(r.teacher_const.sum())), src, f"number of {t} runs with constant test decisions, of {len(r)}")
        for k, s in SUR.items():
            m = M.loc[(t, k)]
            c = CODE[t] + s
            put(f"medAgree{c}Nc", dec(m.agree_nc.median()), src, "median over data sets of the seed-mean agreement, runs with constant decisions left out")
            put(f"min{'Agree'}{c}", dec(m.agree.min()), src, "smallest seed-mean agreement over data sets")
            put(f"min{'Rtwo'}{c}", dec(m.r2.min()), src, f"smallest seed-mean R^2 over data sets ({m.r2.idxmin()})")
            put(f"medDacc{c}", dec(100 * m.d_acc.median(), 1), src, "median over data sets of surrogate minus teacher test accuracy, percentage points")
            put(f"meanDacc{c}", dec(100 * m.d_acc.mean(), 1), src, "mean over data sets of surrogate minus teacher test accuracy, percentage points")
            put(f"maxAbsDacc{c}", dec(100 * m.d_acc.abs().max(), 1), src, f"largest absolute change of the seed-mean test accuracy, percentage points ({m.d_acc.abs().idxmax()})")
    q = M.loc[("qcnn", 2)]
    for x, w in ((0.95, "NinetyFive"), (0.99, "NinetyNine")):
        put(f"nSetsAgreeQPair{w}", str(int((q.agree >= x).sum())), src, f"data sets with seed-mean agreement of the pairwise surrogate of the QCNN at least {x}, of 23")
    for x, w in ((0.9, "Ninety"), (0.95, "NinetyFive")):
        put(f"nSetsRtwoQPair{w}", str(int((q.r2 >= x).sum())), src, f"data sets with seed-mean R^2 of the pairwise surrogate of the QCNN at least {x}, of {q.r2.notna().sum()}")
    put("nSetsRtwo", str(int(q.r2.notna().sum())), src, "data sets with at least one QCNN run whose decisions are not constant")
    for t in ("mlp", "wide"):
        put(f"nSetsRtwo{CODE[t]}PairNinety", str(int((M.loc[(t, 2)].r2 >= 0.9).sum())), src, f"data sets with seed-mean R^2 of the pairwise surrogate of {t} at least 0.9, of {M.loc[(t, 2)].r2.notna().sum()}")
        put(f"nSetsRtwo{CODE[t]}", str(int(M.loc[(t, 2)].r2.notna().sum())), src, f"data sets with at least one {t} run whose decisions are not constant")
    for k, s in SUR.items():
        put(f"nCoef{s}", str(int(R[R.surrogate == k].n_coef.iloc[0])), src, f"coefficients of the order {k} model at N = 12, constant included")
    return ok


def accuracy(B, K, src="results/baselines_n12.csv"):
    A = B.pivot_table(index="name", columns="model", values="acc", aggfunc="mean")
    ba = B.pivot_table(index="name", columns="model", values="bacc", aggfunc="mean")
    maj = B.groupby("name").majority.first()
    rk = A.rank(axis=1, ascending=False).mean()
    for m, c in CODE.items():
        put(f"accMean{c}", dec(A[m].mean()), src, f"mean over 23 data sets of the seed-mean test accuracy, {m}")
        put(f"accMed{c}", dec(A[m].median()), src, f"median over 23 data sets of the seed-mean test accuracy, {m}")
        put(f"baccMean{c}", dec(ba[m].mean()), src, f"mean over 23 data sets of the seed-mean balanced test accuracy, {m}")
        put(f"rank{c}", dec(rk[m], 2), src, f"mean rank among the 7 models with 12 inputs, 1 is best, ties averaged, {m}")
        if m != "qcnn":
            d = 100 * (A[m] - A.qcnn)
            put(f"gapMean{c}Q", dec(d.mean(), 1), src, f"mean over data sets of accuracy of {m} minus accuracy of the QCNN, percentage points")
            put(f"gapMed{c}Q", dec(d.median(), 1), src, f"median over data sets of accuracy of {m} minus accuracy of the QCNN, percentage points")
    put("accMeanMajority", dec(maj.mean()), src, "mean over 23 data sets of the share of the larger class in the test part")
    put("nSetsQAboveMajority", str(int((A.qcnn > maj + 1e-12).sum())), src, "data sets with seed-mean QCNN accuracy above the share of the larger class, of 23")
    both = A.qcnn - A[["additive", "pairwise"]].max(axis=1)
    put("nSetsQBeatsLow", str(int((both > 1e-12).sum())), src, f"data sets where the seed-mean accuracy of the QCNN is above that of the additive and of the pairwise model: {list(both.index[both > 1e-12])}")
    put("accQHerring", dec(A.qcnn["Herring"]), src, "seed-mean accuracy of the QCNN on Herring")
    put("accLowHerring", dec(A.loc["Herring", ["additive", "pairwise"]].max()), src, "larger accuracy of the additive and pairwise models on Herring")
    put("accSdQHerring", dec(B[(B.model == "qcnn") & (B.name == "Herring")].acc.std()), src, "standard deviation over seeds of the accuracy of the QCNN on Herring")
    lr = B[B.model == "mlp"].groupby("name").par.first().astype(float)
    put("nTanhEdge", str(int(np.isclose(lr, 0.03).sum())), src, "data sets where the tanh network takes the largest learning rate of its grid, 0.03")
    n = B.groupby("model").n_params.agg(["min", "max"])
    for m in NET:
        put(f"nPar{CODE[m]}", str(int(n.loc[m, "max"])), src, f"trainable parameters of {m} at N = 12")
    put("nSeeds", str(int(B[B.model == "qcnn"].seed.nunique())), src, "seeds per network and data set")
    put("nSets", str(len(A)), src, "data sets")
    f = "results/rocket_*.csv"
    r = None if K is None else K.groupby("name").acc.mean()
    P = lambda g: PENDING if r is None else g()
    put("accMeanRocket", P(lambda: dec(r.mean())), f, "mean over 23 data sets of the seed-mean test accuracy, ROCKET on full-length series")
    put("accMedRocket", P(lambda: dec(r.median())), f, "median over 23 data sets of the seed-mean test accuracy, ROCKET on full-length series")
    put("nRocketKernels", P(lambda: str(int(K.kernels.iloc[0]))), f, "ROCKET kernels")
    put("nRocketSeeds", P(lambda: str(int(K.seed.nunique()))), f, "ROCKET seeds")
    for m in ("pairwise", "svm", "qcnn"):
        c = CODE[m]
        put(f"gapMeanRocket{c}", P(lambda: dec(100 * (r - A[m]).mean(), 1)), f + "; " + src, f"mean over data sets of ROCKET accuracy minus accuracy of {m}, percentage points")
        put(f"winsRocketVs{c}", P(lambda: str(int((r > A[m] + 1e-12).sum()))), f + "; " + src, f"data sets where ROCKET is more accurate than {m}, of 23")
    return A, maj, r


def tests(tag="n12", suffix="", accs=("additive", "pairwise", "svm", "wide", "cnn", "mlp"), regs=("wide", "mlp", "svm", "cnn")):
    f = RES / f"tests_{tag}.csv"
    T = pd.read_csv(f).set_index("test") if f.exists() else None
    src = f"results/tests_{tag}.csv"
    keys = [(f"acc qcnn - {m}", f"AccQvs{CODE[m]}", 100) for m in accs]
    keys += [(f"{v} order {k}: qcnn - {t}", f"{lab}{s}Qvs{CODE[t]}", 1) for v, lab in (("r2", "Rtwo"), ("kappa", "Kappa")) for t in regs for k, s in SUR.items()]
    for key, name, unit in keys:
        t = None if T is None or key not in T.index else T.loc[key]
        assert t is None or unit == 1 or t.n == N_SETS
        g = lambda h: PENDING if t is None else h()
        fam = "" if t is None else (" (Holm over the primary family)" if t.primary else " (Holm over the secondary family)")
        put(f"pHolm{name}{suffix}", g(lambda: pval(t.p_holm)), src, f"{key}: two-sided Wilcoxon signed-rank test on data-set means, corrected{fam}")
        put(f"pRaw{name}{suffix}", g(lambda: pval(t.p)), src, f"{key}: same test, not corrected")
        put(f"wins{name}{suffix}", g(lambda: str(int(t.wins))), src, f"{key}: data sets with a positive difference")
        put(f"losses{name}{suffix}", g(lambda: str(int(t.losses))), src, f"{key}: data sets with a negative difference")
        put(f"medDiff{name}{suffix}", g(lambda: dec(unit * t["median"], 1 if unit == 100 else 3)), src, f"{key}: median difference" + (", percentage points" if unit == 100 else ""))
        if unit == 1:
            put(f"nTest{name}{suffix}", g(lambda: str(int(t.n))), src, f"{key}: data sets with a defined value for both models")
    return T


def spectrum(S):
    src = "results/spectrum_n12_*.csv"
    if S is not None:
        E = S[[f"E{k}" for k in range(1, 13)]].to_numpy()
        for k in range(1, 7):
            S[f"c{k}"] = E[:, :k].sum(1) / E.sum(1)
        S["high"] = E[:, 4:].sum(1)
    for when, w in (("init", "Init"), ("final", "Final")):
        s = None if S is None else S[S.when == when]
        g = None if s is None else s.groupby("name")
        for k in range(1, 7):
            c = f"c{k}"
            how = f"share of output variance of orders at most {k} under independent uniform inputs, " + ("before training" if when == "init" else "after training")
            if when == "init":
                u = None if s is None else s.drop_duplicates("seed")
                put(f"shareUpTo{WORD[k]}Init", PENDING if u is None else dec(100 * u[c].mean(), 1), src, how + ", percent; mean of the shares of the 10 initial circuits (the same 10 for every data set)")
                put(f"shareUpTo{WORD[k]}InitRatio", PENDING if u is None else dec(100 * u[[f"E{j}" for j in range(1, k + 1)]].to_numpy().sum() / u.variance.sum(), 1), src, how + ", percent; ratio of averages over the 10 initial circuits, the quantity of the theorem")
            else:
                m = None if s is None else g[c].mean()
                put(f"shareUpTo{WORD[k]}Final", PENDING if m is None else dec(100 * m.median(), 1), src, how + ", percent; median over data sets of seed means")
                put(f"shareUpTo{WORD[k]}FinalMean", PENDING if m is None else dec(100 * m.mean(), 1), src, how + ", percent; mean over data sets of seed means")
                put(f"shareUpTo{WORD[k]}FinalLq", PENDING if m is None else dec(100 * m.quantile(0.25), 1), src, how + ", percent; lower quartile over data sets of seed means")
                put(f"shareUpTo{WORD[k]}FinalMin", PENDING if m is None else dec(100 * m.min(), 1), src, how + ", percent; smallest seed mean over data sets")
                put(f"shareUpTo{WORD[k]}RunMin", PENDING if s is None else dec(100 * s[c].min(), 1), src, how + ", percent; smallest value over the 230 trained circuits")
                put(f"nSetsShareUpTo{WORD[k]}Rises", PENDING if m is None else str(int((m > S[S.when == "init"].groupby("name")[c].mean()).sum())), src, how + "; data sets where the seed mean is larger after training, of 23")
    v = None if S is None else S.groupby(["when", "name"]).variance.mean()
    put("varOutInit", PENDING if v is None else dec(v["init"].median(), 4), src, "output variance before the affine head under uniform inputs, before training, mean of the 10 initial circuits")
    put("varOutFinal", PENDING if v is None else dec(v["final"].median(), 4), src, "output variance before the affine head under uniform inputs, after training, median over data sets of seed means")


def truncation(T):
    src = "results/truncation_n12_*.csv"
    for method, name, levels in (("projection", "proj", (1, 2, 3, 4)), ("truncation", "trunc", (2, 3, 4, 5, 6))):
        t = None if T is None else T[T.method == method]
        t = None if t is None or t["name"].nunique() < N_SETS else t.copy()
        if t is not None:
            t.loc[t.const == 1, ["r2", "kappa"]] = np.nan
        if method == "truncation":
            put("nSeedsTrunc", PENDING if t is None else str(int(t.seed.nunique())), src, "seeds per data set of the truncated Pauli propagation")
        for q in levels:
            m = None if t is None else t[t.level == q].groupby("name")[["r2", "agree", "kappa"]].mean()
            what = f"terms of order at most {q} of the exact expansion under uniform inputs" if method == "projection" else f"Pauli strings of weight at most {q}"
            if method == "truncation":
                versus(q, None if m is None else m.r2)
            for v, lab in (("r2", "Rtwo"), ("agree", "Agree"), ("kappa", "Kappa")):
                how = f"{{}} over data sets of the seed-mean {v} between the trained circuit and its {what}, on the first 1000 test inputs, {10 if method == 'projection' else 3} seeds" + ("" if v == "agree" else "; runs with constant decisions left out")
                put(f"{name}{lab}UpTo{WORD[q]}", PENDING if m is None else dec(m[v].median()), src, how.format("median"))
                if v == "r2":
                    put(f"{name}{lab}UpTo{WORD[q]}Lq", PENDING if m is None else dec(m[v].quantile(0.25)), src, how.format("lower quartile"))


def versus(q, t):
    K = read("mechanism_*.csv")
    d = None
    if t is not None and K is not None:
        C = read("replacement_n12.csv")
        C = C[(C.teacher == "qcnn") & (C.surrogate == 1)][["name", "seed", "teacher_const"]]
        K = K[(K.when == "final") & (K.inputs == "data") & (K.order == 2)].merge(C, on=["name", "seed"], validate="one_to_one")
        assert set(K.seed) == {0, 1, 2}
        g = K[K.teacher_const == 0].groupby("name").r2.mean()
        d = (t - g).dropna()
        assert len(d) == t.notna().sum() == len(g)
        if q == 2:
            put("medRtwoQPairFirst", dec(g.median()), "results/mechanism_*.csv", "median over data sets of the seed-mean R^2 on the first 1000 test inputs of the pairwise model fitted to the trained circuit, seeds 0 to 2, runs with constant decisions left out")
    elif q == 2:
        put("medRtwoQPairFirst", PENDING, "results/mechanism_*.csv", "")
    src = "results/truncation_n12_*.csv; results/mechanism_*.csv"
    P = lambda h: PENDING if d is None else h()
    how = f"R^2 of the truncated circuit with cutoff {q} minus R^2 of the fitted pairwise model, trained circuits, seeds 0 to 2, first 1000 test inputs"
    put(f"nTruncBetter{WORD[q]}", P(lambda: str(int((d > 0).sum()))), src, how + ": data sets with a positive difference")
    put(f"nTruncWorse{WORD[q]}", P(lambda: str(int((d < 0).sum()))), src, how + ": data sets with a negative difference")
    put(f"medTruncDiff{WORD[q]}", P(lambda: dec(d.median())), src, how + ": median")


def mechanism(K):
    src = "results/mechanism_*.csv"
    for when, w in (("init", "Init"), ("final", "Final")):
        for inp, i in (("data", "Data"), ("independent", "Indep"), ("uniform", "Unif")):
            for k, s in SUR.items():
                m = None if K is None else K[(K.when == when) & (K.inputs == inp) & (K.order == k)].groupby("name").r2.mean()
                how = dict(data=f"seed-mean R^2 on the first 1000 test inputs of the order {k} model fitted to the circuit output on the training inputs",
                           independent=f"seed-mean R^2 on 1000 new inputs of the order {k} model fitted to the circuit output on 4000 inputs whose columns are drawn independently from the training inputs",
                           uniform=f"seed-mean exact share of the output variance of orders at most {k} under independent uniform inputs (no fit)")[inp]
                how = f"{{}} over data sets of the {how}, main setting, 3 seeds, " + ("before training" if when == "init" else "after training")
                put(f"mechRtwo{i}{w}{s}", PENDING if m is None else dec(m.median()), src, how.format("median"))
                put(f"mechRtwo{i}{w}{s}Lq", PENDING if m is None else dec(m.quantile(0.25)), src, how.format("lower quartile"))
    put("nSeedsMech", PENDING if K is None else str(int(K.seed.nunique())), src, "seeds of the mechanism analysis")


def margins(D):
    for tag in SHARED:
        c, src = SUFFIX[tag], "results/order_shares.csv" if tag not in TUNED else f"results/tuned_order_shares_{tag[6:]}.csv"
        d = None if D is None else D[D.setting == tag]
        for when, w in (("init", "Init"), ("final", "Final")):
            g = None if d is None else d[d.when == when].groupby("name")
            for k in range(1, 5):
                m = None if g is None else g[f"c{k}"].mean()
                how = f"{{}} over data sets of the seed-mean exact share of orders at most {k} in the output variance, independent inputs with the marginals of the training part, percent; {WHAT[tag]}, " + ("before training" if when == "init" else "after training")
                put(f"margShareUpTo{WORD[k]}{w}{c}", PENDING if m is None else dec(100 * m.median(), 1), src, how.format("median"))
                put(f"margShareUpTo{WORD[k]}{w}Lq{c}", PENDING if m is None else dec(100 * m.quantile(0.25), 1), src, how.format("lower quartile"))
                put(f"margShareUpTo{WORD[k]}{w}Mean{c}", PENDING if m is None else dec(100 * m.mean(), 1), src, how.format("mean"))
            for k, word in enumerate(("One", "Two", "Three", "Four", "Higher"), 1):
                if when == "final":
                    m = None if g is None else g[f"p{k}"].mean()
                    how = f"{{}} over data sets of the seed-mean exact share of {'order ' + str(k) if k < 5 else 'the orders 5 and higher'} in the output variance, independent inputs with the marginals of the training part, percent; {WHAT[tag]}, after training"
                    put(f"margShareOrder{word}Final{c}", PENDING if m is None else dec(100 * m.median(), 1), src, how.format("median"))
                    put(f"margShareOrder{word}FinalMean{c}", PENDING if m is None else dec(100 * m.mean(), 1), src, how.format("mean"))
            for k in (1, 2):
                if when == "final":
                    r = None if g is None else g[f"c{k}"].mean() > d[d.when == "init"].groupby("name")[f"c{k}"].mean()
                    put(f"nSetsMargUpTo{WORD[k]}Rises{c}", PENDING if r is None else str(int(r.sum())), src, f"data sets where the seed-mean exact share of orders at most {k} is larger after training, independent inputs with the marginals of the training part; {WHAT[tag]}")
        b = None if d is None else d[d.when == "final"]
        put(f"boundEmpty{c}", PENDING if b is None else dec(100 * (b.B3 + b.B4 > b.variance).mean(), 0), src, f"percent of the trained circuits for which the bounds of the proposition for orders 3 and 4 (sharper form) add up to more than the output variance; {WHAT[tag]}")
        v = None if d is None else d.groupby("name").vmean.first()
        if tag in TUNED:
            assert v is None or np.allclose(v, D[D.setting == tag[6:]].groupby("name").vmean.first(), atol=1e-12)
            continue
        put(f"margVmean{c}", PENDING if v is None else dec(v.mean()), src, f"mean over data sets of the mean over inputs of v_i = 1 - R_i^2 (circular variance measure of the training angles, 0 to 1); {WHAT[tag]}")


def unlabeled(D):
    tags = ("n12", "rank", *TUNED)
    f = [RES / "unlabeled.csv"] + [RES / f"unlabeled_{t}.csv" for t in TUNED]
    U = pd.concat([pd.read_csv(q) for q in f], ignore_index=True) if all(q.exists() for q in f) else None
    if U is not None:
        assert set(U.tag) == set(tags)
        C = pd.concat([pd.read_csv(RES / f"replacement_{t}.csv").assign(tag=t) for t in tags])
        C = C[C.surrogate == 1][["tag", "name", "teacher", "seed", "teacher_const", "n_test"]]
        n = len(U)
        U = U.merge(C, on=["tag", "name", "teacher", "seed"], validate="many_to_one")
        assert len(U) == n
        U.loc[U.teacher_const == 1, ["r2", "kappa"]] = np.nan
        S = U.groupby(["tag", "teacher", "order", "fit", "name"])[["r2", "agree", "kappa"]].mean()
        N = U.groupby(["fit", "name"]).n_fit.agg(["min", "max"])
        assert (N["min"] == N["max"]).all()
        N, e = N["min"], U.groupby("name").n_test.first()
        e = e - e // 2
    P = lambda g: PENDING if U is None else g()
    src = "results/unlabeled.csv; results/unlabeled_tuned_*.csv; results/replacement_*.csv for runs with constant decisions"
    put("nSetsUnlabeled", P(lambda: str(U["name"].nunique())), src, "data sets with at least 800 test inputs, used for the test with extra unlabeled inputs")
    put("nSeedsUnlabeled", P(lambda: str(U.seed.nunique())), src, "seeds of the test with extra unlabeled inputs")
    put("nEvalMinUnlabeled", P(lambda: str(e.min())), src, "smallest number of held-out test inputs in this test")
    put("nEvalMaxUnlabeled", P(lambda: str(e.max())), src, "largest number of held-out test inputs in this test")
    fits = (("train", "Few", "training inputs only"), ("train+unlabeled", "Many", "training inputs plus unlabeled inputs"))
    for key, w, what in fits:
        for q, lab in (("min", "Min"), ("median", "Med"), ("max", "Max")):
            put(f"nFit{lab}{w}", P(lambda: str(int(getattr(N[key], q)()))), src, f"{q} over the 7 data sets of the number of fitting inputs, {what}")
    for tag in tags:
        src = "results/unlabeled.csv" if tag not in TUNED else f"results/unlabeled_{tag}.csv"
        src += f"; results/replacement_{tag}.csv for runs with constant decisions"
        for t in ("qcnn", "mlp", "wide"):
            put(f"nSetsLarge{CODE[t]}{SUFFIX[tag]}", P(lambda: str(int(S.loc[(tag, t, 2, "train")].r2.notna().sum()))), src, f"of the 7 largest test sets, those with a defined R^2 of the {t} network (seeds 0 to 2); {WHAT[tag]}")
            for k, s in SUR.items():
                c = CODE[t] + s + SUFFIX[tag]
                for key, w, what in fits:
                    for v, lab in (("r2", "Rtwo"), ("agree", "Agree"), ("kappa", "Kappa")):
                        how = f"median over the 7 largest test sets of the seed-mean {v} on held-out test inputs, teacher {t}, surrogate order {k}, fitted on {what}; {WHAT[tag]}; " + ("runs with constant outputs left out" if v == "agree" else "runs with constant decisions left out")
                        put(f"med{lab}{c}{w}", P(lambda: dec(S.loc[(tag, t, k, key)][v].median())), src, how)
                put(f"nSetsRtwo{c}ManyBetter", P(lambda: str(int((S.loc[(tag, t, k, "train+unlabeled")].r2 > S.loc[(tag, t, k, "train")].r2).sum()))), src, f"of these data sets, those where extra unlabeled inputs raise the seed-mean R^2, teacher {t}, surrogate order {k}; {WHAT[tag]}")
                m = None if U is None else S.loc[(tag, t, k, "train+unlabeled")].r2
                how = f"on held-out test inputs, fitted with extra unlabeled inputs, teacher {t}, surrogate order {k}, 7 largest test sets, runs with constant decisions left out; {WHAT[tag]}"
                put(f"minRtwo{c}Many", P(lambda: dec(m.min())), src, f"smallest seed-mean R^2 {how}" + ("" if m is None else f" ({m.idxmin()})"))
                put(f"nSetsRtwo{c}ManyNinety", P(lambda: str(int((m >= 0.9).sum()))), src, f"data sets with a seed-mean R^2 of at least 0.9 {how}")
            if tag == "rank" and t == "qcnn" or tag in TUNED:
                g = None if U is None else S.loc[(tag, t, 2)].r2.unstack("fit")
                g = None if g is None else ((g["train+unlabeled"] - g["train"]) / (1 - g["train"])).dropna()
                c = "" if tag == "rank" else CODE[t] + SUFFIX[tag]
                put(f"lossRemovedMed{c}", P(lambda: dec(100 * g.median(), 0)), src, f"pairwise replacement of the {t} network: median over the 7 largest test sets of the share of 1 - R^2 that the extra inputs remove, percent; {WHAT[tag]}")
                put(f"nLossHalf{c}", P(lambda: str(int((g > 0.5).sum()))), src, f"pairwise replacement of the {t} network: data sets where the extra inputs remove more than half of 1 - R^2; {WHAT[tag]}")
        if tag in TUNED:
            g = None if U is None else (S.loc[(tag, "qcnn", 2, "train+unlabeled")].r2 - S.loc[(tag, "wide", 2, "train+unlabeled")].r2).dropna()
            how = f"seed-mean R^2 of the pairwise replacement fitted with extra unlabeled inputs, QCNN against the wide CNN, 7 largest test sets; {WHAT[tag]}"
            put(f"nTestRtwoPairQvsWide{SUFFIX[tag]}Many", P(lambda: str(len(g))), src, "data sets with a value for both networks: " + how)
            put(f"winsRtwoPairQvsWide{SUFFIX[tag]}Many", P(lambda: str(int((g > 0).sum()))), src, "data sets with a higher value for the QCNN: " + how)
    G = None if U is None or D is None else D[(D.when == "final") & D.name.isin(U.name)].merge(U[(U.teacher == "qcnn") & (U.order == 1) & (U.fit == "train") & (U.teacher_const == 0)][["tag", "name", "seed"]].rename(columns=dict(tag="setting")), on=["setting", "name", "seed"]).groupby(["setting", "name"])[["c1", "c2"]].mean()
    for tag in tags:
        s3 = "results/order_shares.csv; results/unlabeled.csv" if tag not in TUNED else f"results/tuned_order_shares_{tag[6:]}.csv; results/unlabeled_{tag}.csv"
        for k, s in SUR.items():
            c = s + SUFFIX[tag]
            g = None if G is None else G.loc[tag][f"c{k}"]
            what = f"exact share of orders at most {k} of the trained QCNN on the 7 largest test sets, independent inputs with the marginals of the training part, runs without constant decisions of the test with extra unlabeled inputs; {WHAT[tag]}"
            put(f"margShareLarge{c}", PENDING if g is None else dec(100 * g.median(), 1), s3, f"median over data sets of the seed-mean {what}, percent")
            for key, w, _ in fits:
                put(f"nSets{w}AboveMarg{c}", PENDING if g is None else str(int((S.loc[(tag, "qcnn", k, key)].r2.dropna() > g).sum())), s3, f"of these data sets, those where the seed-mean R^2 of the order {k} replacement fitted {'without' if w == 'Few' else 'with'} extra unlabeled inputs is above the {what}")


def common(Ms):
    for sweep, tags in SWEEPS:
        src = "results/replacement_{" + ",".join(tags) + "}.csv"
        for t in ("qcnn", "mlp", "wide"):
            ok = None if any(Ms[r] is None for r in tags) else sorted(set.intersection(*[set(Ms[r].loc[(t, 2)].r2.dropna().index) for r in tags]))
            put(f"nSetsCommon{'' if t == 'qcnn' else CODE[t]}{sweep}", PENDING if ok is None else str(len(ok)), src, f"data sets with a defined R^2 of {t} in all four input ranges")
            for r, c in tags.items():
                for k, s in SUR.items():
                    for v, lab in (("r2", "Rtwo"), ("agree", "Agree"), ("kappa", "Kappa")):
                        put(f"med{lab}{CODE[t]}{s}{c}Common", PENDING if ok is None else dec(Ms[r].loc[(t, k)].loc[ok, v].median()), src, f"median over the data sets with a defined R^2 of {t} in all four input ranges of the seed-mean {v}, surrogate order {k}; {WHAT[r]}")


def refit_head(f, y):
    m, s = f.mean(), f.std()
    if s < 1e-9:
        return 0.0, float(np.log(y.mean() / (1 - y.mean())))
    u, w = np.c_[(f - m) / s, np.ones(len(f))], np.zeros(2)
    H0 = np.diag([1e-3, 0.0])
    loss = lambda w: np.logaddexp(0, -(2 * y - 1) * (u @ w)).sum() + 0.5 * w @ H0 @ w
    for _ in range(200):
        p = 1 / (1 + np.exp(-(u @ w)))
        d = np.linalg.solve((u * (p * (1 - p))[:, None]).T @ u + H0 + 1e-9 * np.eye(2), u.T @ (p - y) + H0 @ w)
        t = 1.0
        while loss(w - t * d) > loss(w) + 1e-12 and t > 1e-8:
            t /= 2
        w = w - t * d
        if np.abs(t * d).max() < 1e-9:
            break
    return w[0] / s, w[1] - w[0] * m / s


def runs(tag, kinds=("qcnn", "mlp", "wide")):
    rows = []
    for d in sorted(p for p in (RES / tag).glob("*") if p.is_dir()):
        z = np.load(d / "data.npz")
        ya, yb = z["ya"].astype(float), z["yb"]
        for kind in kinds:
            for f in sorted(d.glob(f"{kind}_s*.npz")):
                r = np.load(f)
                a, b = refit_head(r["za"], ya)
                g = a * r["zb"] + b > 0
                rows.append(dict(name=d.name, kind=kind, seed=int(f.stem.split("_s")[1]), train=float(((r["za"] > 0) == (ya == 1)).mean()),
                                 test=float(((r["zb"] > 0) == (yb == 1)).mean()), const=int((r["zb"] > 0).min() == (r["zb"] > 0).max()), dead=int(np.ptp(r["zb"]) == 0), refit=float((g == (yb == 1)).mean()), rconst=int(g.min() == g.max()), larger=float(max(ya.mean(), 1 - ya.mean()))))
    D = pd.DataFrame(rows)
    if not len(D):
        return None
    n = D.groupby(["kind", "name"]).seed.nunique()
    return D if len(n) == N_SETS * len(kinds) and n.min() >= 3 else None


REFIT, REFIT_RUNS = {}, {}


def fits(tag, suffix, B, A=None):
    src = f"results/{'n12' if tag == 'n12' else tag}/*/*.npz"
    D = REFIT_RUNS[tag] = runs(tag)
    if D is not None and B is not None:
        a = D.groupby(["kind", "name"]).test.mean()
        b = B.groupby(["model", "name"]).acc.mean()
        assert np.allclose(a, b.reindex(a.index), atol=1e-12), tag
    m = None if D is None else D.groupby(["kind", "name"])[["train", "test", "refit", "rconst", "larger"]].mean()
    REFIT[tag] = None if m is None else m.refit["qcnn"]
    for t in ("qcnn", "mlp", "wide"):
        put(f"trainAcc{CODE[t]}{suffix}", PENDING if m is None else dec(m.train[t].mean()), src, f"mean over 23 data sets of the seed-mean training accuracy, {t}; {WHAT[tag]}")
    put(f"accRefitQ{suffix}", PENDING if m is None else dec(m.refit["qcnn"].mean()), src, f"mean over 23 data sets of the seed-mean test accuracy of the QCNN after a new logistic fit of scale and bias to the training labels, circuit unchanged; {WHAT[tag]}")
    put(f"constRefitQ{suffix}", PENDING if m is None else dec(100 * D[D.kind == "qcnn"].rconst.mean(), 1), src, f"percent of the QCNN runs with constant test decisions after this fit; {WHAT[tag]}")
    put(f"nNearLargerTrain{suffix}", PENDING if m is None else str(int((m.train["qcnn"] - m.larger["qcnn"] < 0.03).sum())), src, f"data sets where the seed-mean training accuracy of the QCNN is less than 3 percentage points above the share of the larger class; {WHAT[tag]}")
    new = "accuracy of the QCNN after a new logistic fit of scale and bias to the training labels, seed means"
    compare(f"RefitGainQ{suffix}", None if m is None else m.refit["qcnn"] - m.test["qcnn"], src, f"test {new}, minus the accuracy before this fit; {WHAT[tag]}")
    for k in ("pairwise", "additive"):
        compare(f"AccRefitQvs{CODE[k]}{suffix}", None if m is None or A is None else m.refit["qcnn"] - A[k], src + f"; results/baselines_{tag}.csv", f"test {new}, minus the accuracy of the {k} model fitted to the labels; {WHAT[tag]}")


def control():
    C = pd.read_csv(CTRL)
    C = C[C.n == 12].set_index(["label", "group", "model"])
    src = "control/summary_accuracy.csv"
    for k in (1, 2, 3):
        for g, G in (("local", "Local"), ("long", "Long")):
            c = f"Ord{WORD[k]}{G}"
            put(f"ctrlAcc{c}", dec(C.loc[(f"k{k}", g, "circuit"), "acc_mean"]), src, f"synthetic labels of order {k}, {g} terms: mean test accuracy of the QCNN, 10 seeds")
            for j, s in SUR.items():
                r = C.loc[(f"k{k}", g, f"proj_le{j}")]
                put(f"ctrlRtwo{c}{s}", dec(1 - r.data_rel_mse_mean), src, f"synthetic labels of order {k}, {g} terms: one minus the mean relative squared error of the trained circuit's part of order at most {j}, test inputs, 10 seeds")
                put(f"ctrlAcc{c}{s}", dec(r.acc_mean), src, f"synthetic labels of order {k}, {g} terms: mean test accuracy of the part of order at most {j}, 10 seeds")
                put(f"ctrlAgree{c}{s}", dec(r.agree_circuit_mean), src, f"synthetic labels of order {k}, {g} terms: mean decision agreement of the part of order at most {j} with the circuit, 10 seeds")


def compare(name, d, src, how, unit=100):
    P = lambda g: PENDING if d is None else g()
    pts, dig = (", percentage points", 1) if unit == 100 else ("", 3)
    put(f"medDiff{name}", P(lambda: dec(unit * d.median(), dig)), src, how + ": median over data sets" + pts)
    put(f"meanDiff{name}", P(lambda: dec(unit * d.mean(), dig)), src, how + ": mean over data sets" + pts)
    put(f"wins{name}", P(lambda: str(int((d > 1e-12).sum()))), src, how + ": data sets with a positive difference")
    put(f"losses{name}", P(lambda: str(int((d < -1e-12).sum()))), src, how + ": data sets with a negative difference")
    put(f"pUnitsRaw{name}", P(lambda: pval(signed_rank(units(d, 21)))), src, how + ": two-sided Wilcoxon signed-rank test on 21 units that do not share series, not planned, not corrected")


def change(tag, suffix, M, A):
    src = f"results/replacement_{tag}.csv"
    for t in ("qcnn", "mlp", "wide"):
        d = None if M is None else M.loc[(t, 2)].d_acc
        P = lambda h: PENDING if d is None else h()
        how = f"test accuracy of the pairwise replacement minus that of the network, {t}, seed means; {WHAT[tag]}"
        if tag != "n12":
            put(f"meanDacc{CODE[t]}Pair{suffix}", P(lambda: dec(100 * d.mean(), 1)), src, how + ": mean over 23 data sets, percentage points")
        put(f"accRepl{CODE[t]}{suffix}", P(lambda: dec(A[t].mean() + d.mean())), src, f"mean over 23 data sets of the test accuracy of the pairwise replacement of the {t} network; {WHAT[tag]}")
        put(f"winsDacc{CODE[t]}{suffix}", P(lambda: str(int((d > 1e-12).sum()))), src, how + ": data sets with a positive difference")
        put(f"lossesDacc{CODE[t]}{suffix}", P(lambda: str(int((d < -1e-12).sum()))), src, how + ": data sets with a negative difference")
        put(f"pUnitsRawDacc{CODE[t]}{suffix}", P(lambda: pval(signed_rank(units(d, 21)))), src, how + ": two-sided Wilcoxon signed-rank test on 21 units that do not share series, not planned, not corrected")


def variant(tag):
    c = VARIANTS.get(tag) or TUNED[tag]
    R, B = read(f"replacement_{tag}.csv"), read(f"baselines_{tag}.csv")
    ok = R is not None and B is not None and all(R[R.teacher == t].groupby("name").seed.nunique().reindex(R.name.unique()).min() >= 3 for t in ("qcnn", "mlp", "wide"))
    R, B = (R, B) if ok else (None, None)
    M = None if R is None else seed_means(R)
    src, bs = f"results/replacement_{tag}.csv", f"results/baselines_{tag}.csv"
    replacement(M, src, ["qcnn", "mlp", "wide"], c)
    A = None if B is None else B.pivot_table(index="name", columns="model", values="acc", aggfunc="mean")
    for m in ("qcnn", "mlp", "wide", "additive", "pairwise", "svm"):
        put(f"accMean{CODE[m]}{c}", PENDING if A is None else dec(A[m].mean()), bs, f"mean over 23 data sets of the seed-mean test accuracy, {m}, variant {tag}")
    for t in ("qcnn", "mlp", "wide"):
        r = None if R is None else R[(R.teacher == t) & (R.surrogate == 1)].teacher_const
        put(f"constShare{CODE[t]}{c}", PENDING if R is None else dec(100 * r.mean(), 1), src, f"percent of {t} runs with constant test decisions, variant {tag}")
        put(f"constRuns{CODE[t]}{c}", PENDING if R is None else str(int(r.sum())), src, f"number of {t} runs with constant test decisions, variant {tag}" + ("" if R is None else f", of {len(r)}"))
        put(f"nSetsRtwo{'' if t == 'qcnn' else CODE[t]}{c}", PENDING if M is None else str(int(M.loc[(t, 2)].r2.notna().sum())), src, f"data sets with at least one {t} run whose decisions are not constant, variant {tag}")
        for k, s in SUR.items():
            q = None if M is None else M.loc[(t, k)].r2
            put(f"minRtwo{CODE[t]}{s}{c}", PENDING if q is None else dec(q.min()), src, f"smallest seed-mean R^2 over data sets, {t}, surrogate order {k}" + ("" if q is None else f" ({q.idxmin()})") + f"; {WHAT[tag]}")
            put(f"nSetsRtwo{CODE[t]}{s}Ninety{c}", PENDING if q is None else str(int((q >= 0.9).sum())), src, f"data sets with seed-mean R^2 of the order {k} surrogate of {t} at least 0.9" + ("" if q is None else f", of {q.notna().sum()}") + f"; {WHAT[tag]}")
    put(f"nCoefPair{c}", PENDING if R is None else str(int(R[R.surrogate == 2].n_coef.iloc[0])), src, f"coefficients of the pairwise model, variant {tag}")
    tests(tag, c, ("additive", "pairwise", "svm", "wide", "mlp"), ("wide", "mlp"))
    unit_tests(tag, c, M, A)
    change(tag, c, M, A)
    fits(tag, c, B, A)
    return M, A


def theory():
    t = (HERE / "theorem_shares.txt").read_text()
    row = lambda key: [x.strip() for x in re.search(re.escape(key) + r"\s*&(.*?)\\\\", t).group(1).split("&")]
    src = "theorem_shares.txt"
    for k, (b, l) in enumerate(zip(row("bound"), row(r"$\ge512$")), 1):
        put(f"thBoundUpTo{WORD[k]}", f"{100 * float(b):.1f}", src, f"lower bound on the share of orders at most {k} at every N = 2^L, percent")
        put(f"thLimitUpTo{WORD[k]}", f"{100 * float(l):.1f}", src, f"share of orders at most {k} for N at least 512, percent")


def follow(D):
    pool = {q: [] for q, _ in SWEEPS}
    for tag in SHARED:
        c, J = SUFFIX[tag], None
        src = ("results/order_shares.csv" if tag not in TUNED else f"results/tuned_order_shares_{tag[6:]}.csv") + f"; results/replacement_{tag}.csv"
        if D is not None:
            r = pd.read_csv(RES / f"replacement_{tag}.csv")
            r = r[(r.teacher == "qcnn") & (r.teacher_const == 0)].pivot_table(index=["name", "seed"], columns="surrogate", values="r2")
            d = D[(D.setting == tag) & (D.when == "final")].set_index(["name", "seed"])[["c1", "c2"]]
            J = d.join(r, how="inner").groupby("name").mean()
            assert len(J) == r.index.get_level_values(0).nunique()
            for q, tags in SWEEPS:
                pool[q] += [J] if tag in tags else []
        for k, s in SUR.items():
            g = None if J is None else J[k] - J[f"c{k}"]
            n = "" if J is None else f", {len(J)} data sets"
            how = f"exact share of orders at most {k} (0 to 1, independent inputs with the marginals of the training part) and R^2 of the order {k} replacement on test inputs, trained QCNN, seed means over runs without constant decisions{n}; {WHAT[tag]}"
            put(f"rhoMarg{s}{c}", PENDING if J is None else dec(spearmanr(J[f"c{k}"], J[k]).statistic, 2), src, "Spearman correlation over data sets between " + how)
            put(f"gapMarg{s}{c}", PENDING if J is None else dec(g.median()), src, "median over data sets of R^2 minus share: " + how)
            put(f"gapMargMin{s}{c}", PENDING if J is None else dec(g.min()), src, "smallest value over data sets of R^2 minus share: " + how + ("" if J is None else f" ({g.idxmin()})"))
            put(f"gapMargMax{s}{c}", PENDING if J is None else dec(g.max()), src, "largest value over data sets of R^2 minus share: " + how + ("" if J is None else f" ({g.idxmax()})"))
            put(f"nSetsBelowMarg{s}{c}", PENDING if J is None else str(int((g < 0).sum())), src, "data sets where R^2 is below the share: " + how)
    for q in pool:
        J = pd.concat(pool[q]) if pool[q] else None
        src = f"results/{'tuned_order_shares_*' if q else 'order_shares'}.csv; results/replacement_{'tuned_*' if q else '{quarter,half,n12,rank}'}.csv"
        for k, s in SUR.items():
            put(f"rhoMarg{s}All{q}", PENDING if J is None else dec(spearmanr(J[f"c{k}"], J[k]).statistic, 2), src, f"Spearman correlation between the exact share of orders at most {k} and R^2 of the order {k} replacement of the QCNN over all pairs of data set and input range" + ("" if J is None else f" ({len(J)} pairs)") + "; differences between the input ranges dominate it")


def across(R, B, Ms, As):
    three = B[B.model.isin(NET) & (B.seed < 3)].pivot_table(index="name", columns="model", values="acc", aggfunc="mean")
    low = As["n12"][["additive", "pairwise"]]
    As = dict(As, n12=three.join(low))
    name = lambda t, a, b: f"{CODE[t]}{SUFFIX[a] or 'Main'}Vs{SUFFIX[b] or 'Main'}"
    steps = (("half", "quarter"), ("n12", "half"), ("rank", "n12"), ("rank", "quarter"), ("n12", "quarter"))
    pairs = [("qcnn", a, b) for a, b in steps] + [(t, "long", "n12") for t in ("qcnn", "mlp", "wide")]
    pairs += [(t, a, b) for t in ("additive", "pairwise") for a, b in steps]
    pairs += [(t, "tuned_" + a, "tuned_" + b) for t in ("qcnn", "mlp", "wide") for a, b in steps]
    pairs += [(t, "tuned_" + a, a) for t in ("qcnn", "mlp", "wide") for a in RANGES] + [(t, "tuned_n12", "long") for t in ("qcnn", "mlp", "wide")]
    for t, a, b in pairs:
        d = None if As[a] is None or As[b] is None else As[a][t] - As[b][t]
        compare("Acc" + name(t, a, b), d, f"results/baselines_{a}.csv; results/baselines_{b}.csv", f"test accuracy of {t}, {WHAT[a]}, minus {WHAT[b]}, " + ("deterministic" if t in low else "means over seeds 0 to 2 in both settings"))
    for a, b in steps:
        a, b = "tuned_" + a, "tuned_" + b
        d = None if REFIT[a] is None or REFIT[b] is None else REFIT[a] - REFIT[b]
        compare("AccRefit" + name("qcnn", a, b), d, f"results/{a}/*/*.npz; results/{b}/*/*.npz", f"test accuracy of the QCNN after a new logistic fit of scale and bias to the training labels, {WHAT[a]}, minus {WHAT[b]}, means over seeds 0 to 2 in both settings")
        for t in ("qcnn", "mlp", "wide"):
            for k, s in SUR.items():
                d = None if Ms[a] is None or Ms[b] is None else (Ms[a].loc[(t, k)].r2 - Ms[b].loc[(t, k)].r2).dropna()
                n = "" if d is None else f", {len(d)} data sets with a value in both"
                compare(f"Rtwo{s}" + name(t, a, b), d, f"results/replacement_{a}.csv; results/replacement_{b}.csv", f"seed-mean R^2 of the order {k} replacement of {t}, {WHAT[a]}, minus {WHAT[b]}{n}", unit=1)
    m = seed_means(R[R.seed < 3])
    for a, b in [("long", "n12")] + [("tuned_" + r, r) for r in RANGES]:
        for t in ("qcnn", "mlp", "wide"):
            d = (Ms[a].loc[(t, 2)].r2 - (m if b == "n12" else Ms[b]).loc[(t, 2)].r2).dropna()
            compare("RtwoPair" + name(t, a, b), d, f"results/replacement_{a}.csv; results/replacement_{b}.csv", f"seed-mean R^2 of the pairwise replacement of {t}, {WHAT[a]}, minus {WHAT[b]}, seeds 0 to 2 in both settings, {len(d)} data sets with a value in both", unit=1)
            put("nTestRtwoPair" + name(t, a, b), str(len(d)), f"results/replacement_{a}.csv; results/replacement_{b}.csv", f"data sets with a value in both settings, {t}, {WHAT[a]} and {WHAT[b]}")
    d = (Ms["n12"].loc[("cnn", 2)].r2 - Ms["n12"].loc[("wide", 2)].r2).dropna()
    compare("RtwoPairCnnVsWide", d, "results/replacement_n12.csv", f"seed-mean R^2 of the pairwise replacement of the matched CNN minus that of the wide CNN, main setting, {len(d)} data sets with a value for both", unit=1)
    put("nTestRtwoPairCnnVsWide", str(len(d)), "results/replacement_n12.csv", "data sets with a value for both networks")
    for k, s in SUR.items():
        for v, lab in (("r2", "Rtwo"), ("agree", "Agree")):
            put(f"med{lab}Q{s}ThreeSeeds", dec(m.loc[("qcnn", k)][v].median()), "results/replacement_n12.csv", f"median over data sets of the seed-mean {v}, teacher qcnn, surrogate order {k}, main setting with seeds 0 to 2 only")
    for t in ("qcnn", "mlp", "wide"):
        put(f"accMean{CODE[t]}ThreeSeeds", dec(three[t].mean()), "results/baselines_n12.csv", f"mean over 23 data sets of the seed-mean test accuracy, {t}, main setting with seeds 0 to 2 only")


def learned(Ms, Bs, ok):
    for tag, c in TUNED.items():
        M, B, src = Ms[tag], Bs[tag], f"results/replacement_{tag}.csv; results/baselines_{{n12,{tag}}}.csv"
        q = B[B.model == "qcnn"].groupby("name")
        near = (q.acc.mean() - B.groupby("name").majority.first()) < 0.05
        put(f"nNearLarger{c}", str(int(near.sum())), src, f"data sets where the seed-mean accuracy of the QCNN is less than 5 percentage points above the share of the larger class; {WHAT[tag]}")
        own = list(q.bacc.mean().index[q.bacc.mean() > 0.55])
        put(f"nInformative{c}", str(len(own)), src, f"data sets with mean balanced test accuracy of the QCNN above 0.55 in the same range; {WHAT[tag]}")
        for t in ("qcnn", "mlp", "wide"):
            for sets, w, what in ((ok, "Inf", "the main setting"), (own, "InfOwn", "the same range")):
                for k, s in SUR.items():
                    m = M.loc[(t, k)].r2.reindex(sets).dropna()
                    put(f"medRtwo{CODE[t]}{s}{c}{w}", dec(m.median()), src, f"median of the seed-mean R^2, teacher {t}, surrogate order {k}, over the {len(m)} data sets with a defined value among the {len(sets)} with a balanced accuracy of the QCNN above 0.55 in {what}; {WHAT[tag]}")
                put(f"nSetsRtwo{CODE[t]}{c}{w}", str(len(m)), src, f"data sets with a defined R^2 of {t} among those with a balanced accuracy of the QCNN above 0.55 in {what}; {WHAT[tag]}")


def failures(Rs, Ms, As):
    n, n2, n3 = 0, 0, 0
    for tag, c in {**TUNED, **{t: SUFFIX[t] or "ThreeSeeds" for t in (*RANGES, "long")}}.items():
        k, src = REFIT_RUNS[tag], f"results/{tag}/*/*.npz"
        k = k[k.seed < 3]
        for t in ("qcnn", "mlp", "wide"):
            put(f"deadRuns{CODE[t]}{c}", str(int(k[k.kind == t].dead.sum())), src, f"of {int((k.kind == t).sum())} runs (seeds 0 to 2) of {t}, those whose output is the same number for every test input; {WHAT[tag]}")
        if tag in TUNED:
            w = k[k.kind == "wide"]
            assert (w.dead <= w.const).all()
            lr = {p.parent.name: json.loads(p.read_text())["lr"] for p in (RES / tag).glob("*/lr_wide.json")}
            n, n2, n3 = n + int(w.const.sum()), n2 + int(w.dead.sum()), n3 + int(w.dead[w.name.map(lr) > 0.02].sum())
        r = Rs[tag][(Rs[tag].surrogate == 1) & (Rs[tag].seed < 3)].groupby("teacher").teacher_const.agg(["mean", "sum"])
        assert (r["sum"].reindex(["qcnn", "mlp", "wide"]) == k.groupby("kind").const.sum().reindex(["qcnn", "mlp", "wide"])).all(), tag
        if tag == "n12":
            for t in ("qcnn", "mlp", "wide"):
                put(f"constShare{CODE[t]}ThreeSeeds", dec(100 * r["mean"][t], 1), "results/replacement_n12.csv", f"percent of the {t} runs with constant test decisions, main setting with seeds 0 to 2 only")
    src = "results/tuned_*/*/wide_s*.npz"
    total = sum(int((REFIT_RUNS[t].kind == "wide").sum()) for t in TUNED)
    put("nRunsTunedNet", str(total), src, "runs of each network in the tuned sweep")
    put("constRunsWideTuned", str(n), src, f"runs of the wide CNN with constant test decisions in the four tuned ranges, of {total}")
    put("deadRunsWideTuned", str(n2), src, "of these runs, those whose output is the same number for every test input")
    put("deadRunsWideTunedLarge", str(n3), src + "; results/tuned_*/*/lr_wide.json", "of these runs without any output variance, those with one of the two larger learning rates of the grid, 0.03 and 0.1")
    lr = pd.Series({p.parent.name: json.loads(p.read_text())["lr"] for p in (RES / "tuned_n12").glob("*/lr_wide.json")})
    top = sorted(lr.index[np.isclose(lr, 0.1)])
    w = REFIT_RUNS["tuned_n12"]
    w = w[(w.kind == "wide") & w.name.isin(top)]
    src = "results/tuned_n12/*/lr_wide.json; results/tuned_n12/*/wide_s*.npz"
    put("runsWideTunedMainEdge", str(len(w)), src, f"runs of the wide CNN on the data sets where it takes the largest rate 0.1 in the tuned sweep with largest angle pi: {top}")
    put("deadRunsWideTunedMainEdge", str(int(w.dead.sum())), src, "of these runs, those whose output is the same number for every test input")
    a = As["tuned_n12"].wide.copy()
    a[top] = As["long"].wide[top]
    put("accMeanWideTunedMainMixed", dec(a.mean()), "results/baselines_tuned_n12.csv; results/baselines_long.csv", f"mean over 23 data sets of the test accuracy of the wide CNN, tuned, largest angle pi, but with the values of the setting with 1600 steps and the rates of the main setting on {top}")
    for tag, c in TUNED.items():
        r = Rs[tag][Rs[tag].surrogate == 1].pivot_table(index="name", columns="teacher", values="teacher_const", aggfunc="sum")
        ok = r.index[(r.qcnn == 0) & (r.wide == 0)]
        q, w = Ms[tag].loc[("qcnn", 2)].r2.reindex(ok), Ms[tag].loc[("wide", 2)].r2.reindex(ok)
        src = f"results/replacement_{tag}.csv"
        put(f"nSetsNoConst{c}", str(len(ok)), src, f"data sets without a constant run of the QCNN or the wide CNN; {WHAT[tag]}")
        put(f"winsRtwoPairQvsWide{c}NoConst", str(int((q > w).sum())), src, f"of these data sets, those where the pairwise R^2 of the QCNN is higher than that of the wide CNN; {WHAT[tag]}")
    s = [B.groupby(["model", "seed"]).acc.mean().unstack().std(axis=1).max() for B in (read(f"baselines_{t}.csv").query("model in ('qcnn', 'mlp', 'wide')") for t in TUNED)]
    r = pd.concat([Rs[t][Rs[t].surrogate == 2].assign(tag=t) for t in ("n12", "n16", *TUNED)]).query("teacher_const == 1 and teacher != 'cnn'").sort_values("agree")
    assert r.agree.iloc[1] > 0.99 and tuple(r.iloc[0][["tag", "teacher"]]) == ("tuned_half", "wide")
    put("agreeWideWine", dec(r.agree.iloc[0], 2), "results/replacement_tuned_half.csv", f"agreement of the pairwise replacement in the only run with constant decisions of the QCNN, the tanh network, and the wide CNN that is below 0.99 in the settings of Table 1 ({r['name'].iloc[0]}, seed {r.seed.iloc[0]})")
    put("sdSeedAccMaxTuned", dec(np.ceil(1000 * max(s)) / 10, 1), "results/baselines_tuned_*.csv", "largest standard deviation over the 3 seeds of the mean test accuracy over 23 data sets, three networks and four tuned ranges, percentage points, rounded up")


def edges():
    names = sorted(p.name for p in (RES / "n12").iterdir() if p.is_dir())
    assert len(names) == N_SETS
    for t in ("qcnn", "mlp", "wide"):
        total, grids = np.zeros(2, int), set()
        for tag in ("n12", *TUNED):
            f = [RES / tag / n / f"lr_{t}.json" for n in names]
            J = [json.loads(q.read_text()) for q in f] if all(q.exists() for q in f) else None
            hit = None
            if J is not None and all(j["lr"] is not None for j in J):
                G = {tuple(sorted(float(g) for g in j["grid"])) for j in J}
                assert len(G) == 1
                G, lr = G.pop(), np.array([j["lr"] for j in J])
                hit = np.array([np.isclose(lr, G[-1]).sum(), np.isclose(lr, G[0]).sum()])
                if tag in TUNED:
                    total += hit
                    grids.add(G)
            for i, (pre, word) in enumerate((("nEdge", "largest"), ("nLowEdge", "smallest"))):
                put(f"{pre}{CODE[t]}{SUFFIX[tag]}", PENDING if hit is None else str(hit[i]), f"results/{tag}/*/lr_{t}.json", f"data sets, of 23, where {t} takes the {word} learning rate of its grid" + ("" if hit is None else f" {G}") + f"; {WHAT[tag]}")
        for i, (pre, word) in enumerate((("nEdge", "largest"), ("nLowEdge", "smallest"))):
            put(f"{pre}{CODE[t]}Tuned", str(total[i]) if len(grids) == 1 else PENDING, f"results/tuned_*/*/lr_{t}.json", f"choices, of {4 * N_SETS} (23 data sets in four input ranges), where {t} takes the {word} learning rate of its longer grid")
    put("nChoicesTuned", str(4 * N_SETS), "results/tuned_*/*/lr_*.json", "choices of the learning rate for each network in the tuned sweep, 23 data sets in four input ranges")


def summary(As):
    src = "results/baselines_*.csv; results/replacement_*.csv"
    six = ("quarter", "half", "n12", "rank", "long", "n16")
    g = lambda how, name, tags=six: max(UNITP[(t, how, name)] for t in tags)
    put("pUnitsAccPairMax", pval(g(21, "AccQvsPair")), src, "largest corrected p on 21 units, QCNN against the pairwise model fitted to the labels, six settings")
    put("pPartsAccPairMax", pval(g(19, "AccQvsPair")), src, "the same on 19 units")
    put("pFamiliesAccPairMax", pval(g(17, "AccQvsPair")), src, "the same on 17 units")
    put("pFamiliesAccPairRangeMax", pval(g(17, "AccQvsPair", ("quarter", "half", "rank", "n16"))), src, "the same on 17 units, all settings except the main setting and 1600 steps")
    put("pUnitsAccAddMax", pval(g(21, "AccQvsAdd", ("quarter", "half", "n12"))), src, "largest corrected p on 21 units, QCNN against the additive model fitted to the labels, three narrower ranges")
    put("pUnitsRtwoPairNetMax", pval(max(g(21, f"RtwoPairQvs{m}", ("quarter", "half", "n12")) for m in ("Wide", "Tanh"))), src, "largest corrected p on 21 units, R^2 of the pairwise replacement of the QCNN against that of the wide CNN and the tanh network, three narrower ranges")
    put("pUnitsAccMainMax", pval(max(UNITP[("n12", 21, f"AccQvs{CODE[m]}")] for m in ("additive", "pairwise", "svm", "wide", "cnn", "mlp"))), src, "largest corrected p on 21 units, accuracy of the QCNN against the six other models, main setting")
    d = [abs(float(r[1].replace(r"\ensuremath{", "").rstrip("}"))) for r in ROWS if r[0] in [f"meanDaccQPair{c}" for c in ("", "Quarter", "Half", "Long", "Sixteen")]]
    assert len(d) == 5
    put("maxMeanDaccQPair", dec(max(d), 1), src, "largest absolute mean change of the test accuracy by the pairwise replacement of the QCNN, percentage points, all settings except evenly spread angles")
    ten, narrow = (*six, *TUNED), ("tuned_quarter", "tuned_half", "tuned_n12")
    assert len(ten) == 10 and all(As[t].pairwise.mean() > As[t].qcnn.mean() for t in ten)
    assert all(np.allclose(As[t][["additive", "pairwise", "svm"]], As[t[6:]][["additive", "pairwise", "svm"]]) for t in TUNED)
    fitsets = {tuple(As[t][["additive", "pairwise"]].to_numpy().round(9).ravel()) for t in ten}
    put("nLabelFits", str(len(fitsets)), src, "different sets of additive and pairwise models fitted to the labels among the ten settings (the others see the same inputs)")
    for how, w in ((21, "Units"), (17, "Families")):
        put(f"nSettingsSig{w}", str(sum(UNITP[(t, how, "AccQvsPair")] < 0.05 for t in ten)), src, f"settings, of ten, with a corrected p below 0.05 for the accuracy of the QCNN against the pairwise model fitted to the labels on {how} units")
    put("nSettings", str(len(ten)), src, "settings in all: six with the learning rates of the main setting and four tuned input ranges")
    for how, pre in ((23, "pHolm"), (21, "pUnits"), (19, "pParts"), (17, "pFamilies")):
        what = f"QCNN against the pairwise model fitted to the labels, corrected p on {how} {'data sets' if how == 23 else 'units'}: largest value over "
        put(f"{pre}AccPairMaxTuned", pval(g(how, "AccQvsPair", TUNED)), src, what + "the four tuned input ranges")
        put(f"{pre}AccPairMaxButOne", pval(g(how, "AccQvsPair", [t for t in ten if t != "tuned_n12"])), src, what + "all ten settings except the tuned one with largest angle pi")
    for m in ("Wide", "Tanh"):
        for k in SUR.values():
            put(f"pUnitsRtwo{k}Qvs{m}MaxTuned", pval(g(21, f"Rtwo{k}Qvs{m}", narrow)), src, f"largest corrected p on 21 units, R^2 of the {k} replacement of the QCNN against that of the {m} network, tuned, largest angles pi/4, pi/2, and pi")
    d = [abs(float(r[1].replace(r"\ensuremath{", "").rstrip("}"))) for r in ROWS if r[0] in [f"meanDaccQPair{SUFFIX[t]}" for t in narrow]]
    assert len(d) == 3
    put("maxMeanDaccQPairTuned", dec(max(d), 1), src, "largest absolute mean change of the test accuracy by the pairwise replacement of the QCNN, percentage points, tuned, largest angles pi/4, pi/2, and pi")
    z = pd.Series(0.0, index=As["n12"].index)
    for how, w in ((21, "Units"), (19, "Parts"), (17, "Families")):
        put(f"n{w}", str(len(units(z, how))), src, f"number of units, see the note on overlap: {how}")


SHORT = {"DistalPhalanxOutlineCorrect": "DistalPhalanxOC", "MiddlePhalanxOutlineCorrect": "MiddlePhalanxOC", "PhalangesOutlinesCorrect": "PhalangesOC",
         "ProximalPhalanxOutlineCorrect": "ProximalPhalanxOC", "GunPointMaleVersusFemale": "GunPointMvF"}
SHORTNOTE = "OC stands for OutlineCorrect (OutlinesCorrect for Phalanges) and MvF for MaleVersusFemale."


def table(name, caption, label, spec, head, body, foot="", size=r"\small", pos="t", sep=None):
    s = [rf"\begin{{table}}[{pos}]", rf"\caption{{{caption}}}\label{{{label}}}", r"\centering\smallskip", size + (rf"\setlength{{\tabcolsep}}{{{sep}pt}}" if sep else "")]
    s += [rf"\begin{{tabular}}{{@{{}}{spec}@{{}}}}", r"\toprule", *head, r"\midrule", *body, r"\bottomrule", r"\end{tabular}"]
    s += ([foot] if foot else []) + [r"\end{table}", ""]
    s = "\n".join(s)
    assert s.isascii() and "%" not in s, name
    (OUT / "tables" / name).write_text(s, encoding="ascii", newline="\n")


def tab_replacement(M):
    body = []
    for j, t in enumerate(["qcnn", "mlp", "wide", "cnn", "svm"]):
        if j:
            body.append(r"\addlinespace")
        for k in (1, 2):
            m = M.loc[(t, k)]
            v = [f"{cell(m[c].median())} & {cell(m[c].quantile(0.25))}" for c in ("r2", "agree", "kappa")]
            body.append(" & ".join([LONGNAME[t] if k == 1 else "", "additive" if k == 1 else "pairwise", *v, cell(100 * m.d_acc.median(), 1), cell(100 * m.d_acc.mean(), 1)]) + r"\\")
    head = [r"& & \multicolumn{2}{c}{$R^2$} & \multicolumn{2}{c}{Agreement} & \multicolumn{2}{c}{Cohen's $\kappa$} & \multicolumn{2}{c}{Accuracy change}\\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}",
            r"Trained model & Replacement & med. & l.q. & med. & l.q. & med. & l.q. & med. & mean\\"]
    cap = (r"Replacement test. An additive model (\nCoefAdd{} coefficients) or a pairwise model (\nCoefPair{} coefficients) is fitted to the outputs of a trained model "
           r"on the training inputs and compared with it on the test inputs. Entries are medians (med.) and lower quartiles (l.q.) over the data sets of the mean over seeds. "
           r"Accuracy change is the test accuracy of the replacement minus that of the trained model, in percentage points. "
           r"Runs with constant test decisions are left out of $R^2$ and $\kappa$, which leaves \nSetsRtwo{} of \nSets{} data sets for the QCNN, and are kept in agreement, where they count as 1 or slightly less. "
           r"This affects mostly the matched CNN, with \constRunsCnn{} constant runs of 230.")
    table("tab_replacement.tex", cap, "tab:replacement", "ll" + "cc" * 3 + "rr", head, body, size=r"\footnotesize", pos="!htbp")


def tab_accuracy(A, maj, r, B, T):
    ba = B.pivot_table(index="name", columns="model", values="bacc", aggfunc="mean").mean()
    rk = A.rank(axis=1, ascending=False).mean()
    n = B.groupby("model").n_params.max()
    par = dict(additive=n.additive, pairwise=n.pairwise, qcnn=n.qcnn, mlp=n.mlp, cnn=n.cnn, wide=n.wide)
    body = []
    for m in rk.sort_values().index:
        row = [LONGNAME[m], str(int(par[m])) if m in par else "--", cell(A[m].mean()), cell(ba[m]), cell(rk[m], 2)]
        if m == "qcnn":
            row += ["--"] * 4
        else:
            t = T.loc[f"acc qcnn - {m}"]
            row += [cell(-100 * t["median"], 1), f"{int(t.losses)}/{int(t.wins)}", pval(t.p_holm), rf"\pUnitsAccQvs{CODE[m]}"]
        body.append(" & ".join(row) + r"\\")
    body.append(r"\midrule")
    body.append(" & ".join([r"ROCKET, full length", "--", r"\accMeanRocket", "--", "--", *(["--"] * 4 if r is None else [cell(100 * (r - A.qcnn).median(), 1), f"{int((r > A.qcnn + 1e-12).sum())}/{int((r < A.qcnn - 1e-12).sum())}", "--", "--"])]) + r"\\")
    body.append(" & ".join(["Larger class", "--", cell(maj.mean()), "0.500", "--", cell(100 * (maj - A.qcnn).median(), 1), f"{int((maj > A.qcnn + 1e-12).sum())}/{int((maj < A.qcnn - 1e-12).sum())}", "--", "--"]) + r"\\")
    head = [r"& & \multicolumn{3}{c}{Test accuracy} & \multicolumn{4}{c}{Comparison with the QCNN}\\", r"\cmidrule(lr){3-5}\cmidrule(l){6-9}",
            r"Model & Parameters & mean & balanced & rank & median gap & more/less accurate & $p$, all sets & $p$, \nUnits{} units\\"]
    cap = (r"Test accuracy on \nSets{} data sets. The additive and pairwise models in this table are fitted to the labels. Mean, balanced accuracy, and rank (1 is best, among the seven models with "
           r"12 inputs) are averages over the data sets of the mean over seeds. Median gap is the accuracy of the model minus that of the QCNN in percentage points. "
           r"More/less accurate counts the data sets where the model is more or less accurate than the QCNN; ties make up the rest. "
           r"The last two columns are from two-sided Wilcoxon signed-rank tests with the Holm correction over the primary comparisons, over all \nSets{} data sets as planned and over the \nUnits{} units that do not share series (Section~\ref{sec:setup}). "
           r"ROCKET uses the series at full length and \nRocketKernels{} kernels; no test was planned for it.")
    table("tab_accuracy.tex", cap, "tab:accuracy", "lrccccccc", head, body)


def tab_app_replacement(M, name, label, teachers, what):
    cols = [("r2", "$R^2$"), ("agree", "Agreement"), ("kappa", r"$\kappa$")] if len(teachers) == 2 else [("r2", "$R^2$"), ("kappa", r"$\kappa$")]
    sets = sorted(M.index.get_level_values("name").unique())
    g = lambda t, k, c, s: M[c].get((t, k, s), np.nan)
    body = [" & ".join([SHORT.get(s, s)] + [cell(g(t, k, c, s)) for t in teachers for c, _ in cols for k in (1, 2)]) + r"\\" for s in sets]
    body += [r"\midrule", " & ".join(["Median"] + [cell(M.loc[(t, k)][c].median()) for t in teachers for c, _ in cols for k in (1, 2)]) + r"\\"]
    w, nc = 2 * len(cols), 2 * len(cols) * len(teachers)
    h1 = " & ".join([""] + [rf"\multicolumn{{{w}}}{{c}}{{{LONGNAME[t]}}}" for t in teachers]) + r"\\"
    r1 = "".join(rf"\cmidrule({'l' if i == len(teachers) - 1 else 'lr'}){{{2 + i * w}-{1 + (i + 1) * w}}}" for i in range(len(teachers)))
    h2 = " & ".join([""] + [rf"\multicolumn{{2}}{{c}}{{{n}}}" for _ in teachers for _, n in cols]) + r"\\"
    h3 = " & ".join(["Data set"] + ["add.", "pair."] * (nc // 2)) + r"\\"
    cap = (rf"Replacement test per data set for {what}: mean over seeds on the test inputs of the additive (add.) and pairwise (pair.) replacement. "
           r"A dash marks data sets on which every run gave constant test decisions, for which $R^2$ and $\kappa$ are not used. " + SHORTNOTE)
    table(name, cap, label, "l" + "c" * nc, [h1, r1, h2, h3], body, size=r"\footnotesize", pos="!htbp")


def tab_app_accuracy(A, maj, r, B):
    sd = B.pivot_table(index="name", columns="model", values="acc", aggfunc="std")
    cols = ["qcnn", "mlp", "cnn", "wide", "additive", "pairwise", "svm"]
    f = lambda s, m: cell(A.loc[s, m]) + (f" ({sd.loc[s, m]:.3f})" if m in NET else "")
    body = [" & ".join([SHORT.get(s, s)] + [f(s, m) for m in cols] + [cell(np.nan if r is None else r[s]), cell(maj[s])]) + r"\\" for s in A.index]
    body += [r"\midrule", " & ".join(["Mean"] + [cell(A[m].mean()) for m in cols] + [cell(np.nan if r is None else r.mean()), cell(maj.mean())]) + r"\\"]
    head = [r"Data set & QCNN & Tanh & Matched CNN & Wide CNN & Additive & Pairwise & SVM & ROCKET & Larger\\", r"& & network & & & model & model & & & class\\"]
    cap = (r"Test accuracy per data set. Networks: mean over \nSeeds{} seeds, with the standard deviation in parentheses. The additive model, the pairwise model, and the support vector machine (SVM) are deterministic. "
           r"ROCKET: mean over \nRocketSeeds{} seeds on the series at full length. Larger class is the share of the larger class in the test part. " + SHORTNOTE)
    table("tab_app_accuracy.tex", cap, "tab:app-accuracy", "l" + "c" * 9, head, body, size=r"\footnotesize", pos="!htbp", sep=4.5)


def tab_app_data(B, R, K):
    d = B.drop_duplicates("name").set_index("name")
    L = None if K is None else K.groupby("name").length.first()
    c = R[R.surrogate == 1].pivot_table(index="name", columns="teacher", values="teacher_const", aggfunc="sum")
    body = [" & ".join([s, str(d.n_train[s]), str(d.n_test[s]), "--" if L is None else str(L[s]), cell(d.majority[s])] + [str(int(c.loc[s, t])) for t in NET]) + r"\\" for s in d.index]
    head = [r"& Training & Test & Series & Larger & \multicolumn{4}{c}{Runs with constant decisions}\\", r"\cmidrule(l){6-9}", r"Data set & series & series & length & class & QCNN & Tanh & Wide & Matched\\"]
    cap = (r"Data sets. Training series counts the series used, at most 500; test series counts the official test part without series that also occur in the training part. "
           r"Larger class is the share of the larger class in the test part. The last columns count, of \nSeeds{} seeds, the runs whose test decisions are all equal.")
    table("tab_app_data.tex", cap, "tab:app-data", "lrrrccccc", head, body, size=r"\footnotesize", pos="!hbp")


def tab_app_tests(T):
    body = []
    for v, lab in (("r2", "$R^2$"), ("kappa", r"$\kappa$")):
        for k in (1, 2):
            for t in ("wide", "mlp", "svm", "cnn"):
                x = T.loc[f"{v} order {k}: qcnn - {t}"]
                body.append(" & ".join([lab, "additive" if k == 1 else "pairwise", LONGNAME[t], cell(x["median"]), f"{int(x.wins)}/{int(x.losses)}", pval(x.p_holm) + (r"\textsuperscript{a}" if x.primary else ""), rf"\pUnits{dict(r2='Rtwo', kappa='Kappa')[v]}{SUR[k]}Qvs{CODE[t]}"]) + r"\\")
            body.append(r"\addlinespace")
    cap = (r"Is the QCNN easier to replace than other models? Differences of $R^2$ or $\kappa$ of the replacement, QCNN minus the other model, over the 22 data sets with a defined value. "
           r"Higher/lower counts the data sets where the value is higher or lower for the QCNN; ties make up the rest. The last two columns are from two-sided Wilcoxon signed-rank tests with the Holm correction, over all data sets and over the units that do not share series (at most \nUnits).")
    foot = r"\par\smallskip{\footnotesize \textsuperscript{a} Primary comparison, corrected together with the accuracy comparisons of Table~\ref{tab:accuracy}. All others are corrected as one family of 15.}"
    table("tab_app_tests.tex", cap, "tab:app-tests", "lllcccc", [r"Measure & Replacement & Compared with & Median difference & Higher/lower & $p$, all sets & $p$, units\\"], body[:-1], foot, size=r"\footnotesize", pos="!htbp")


PLANNED = [("", "Main setting"), ("Sixteen", "16 inputs")]
FOUR = [r"Largest angle $\pi/4$", r"Largest angle $\pi/2$", r"Largest angle $\pi$", "Evenly spread angles"]
TUNEDSET = list(zip(TUNED.values(), FOUR))
FIRSTSET = list(zip(("Quarter", "Half", "", "Rank"), FOUR))
LONG = ("Long", r"1600 steps, angle $\pi$")
NETS = (("Q", "QCNN"), ("Tanh", "Tanh network"), ("Wide", "Wide CNN"))
OLDRATES = "rates of the main setting"


def setting_rows(sets):
    out = []
    for i, (c, lab) in enumerate(sets):
        out += [r"\addlinespace"] if i else []
        for j, (t, nm) in enumerate(NETS):
            out.append(" & ".join([lab if j == 0 else "", nm, rf"\nSetsRtwo{'' if t == 'Q' else t}{c}", rf"\medRtwo{t}Add{c}", rf"\medRtwo{t}Pair{c}", rf"\medAgree{t}Pair{c}", rf"\medKappa{t}Pair{c}",
                                   rf"\trainAcc{t}{c}", rf"\accMean{t}{c}", rf"\accMeanAdd{c}" if j == 0 else "", rf"\accMeanPair{c}" if j == 0 else ""]) + r"\\")
    return out


SETHEAD = [r"& & & \multicolumn{4}{c}{Replacement of the network} & \multicolumn{2}{c}{Accuracy of} & \multicolumn{2}{c}{Test accuracy,}\\",
           r"& & Data & \multicolumn{2}{c}{$R^2$} & Agreem. & $\kappa$ & \multicolumn{2}{c}{the network} & \multicolumn{2}{c}{fitted to labels}\\",
           r"\cmidrule(lr){4-5}\cmidrule(lr){6-6}\cmidrule(lr){7-7}\cmidrule(lr){8-9}\cmidrule(l){10-11}", r"Setting & Network & sets & add. & pair. & pair. & pair. & training & test & add. & pair.\\"]


def group(text, columns):
    return rf"\multicolumn{{{columns}}}{{@{{}}l@{{}}}}{{\emph{{{text}}}}}\\"


def tab_robustness():
    body = [group("Planned settings, 400 steps, learning rates chosen in the main setting", 11), r"\addlinespace[2pt]", *setting_rows(PLANNED), r"\midrule",
            group("Input ranges, 1600 steps, learning rates chosen in each range (added later)", 11), r"\addlinespace[2pt]", *setting_rows(TUNEDSET)]
    cap = (r"Replacement and accuracy in the planned settings and over the four input ranges. "
           r"$R^2$, agreement, and $\kappa$ of the additive (add.) and pairwise (pair.) replacement are medians over the data sets of the mean over seeds, and accuracies are means. "
           r"$R^2$ and $\kappa$ leave out runs with constant test decisions, and the third column counts the data sets that remain, of \nSets{}. Agreement keeps these runs. They count as 1 or slightly less, except for one run of the wide CNN at $\pi/2$ (\agreeWideWine). "
           r"The main setting has \nSeeds{} seeds, the others \nSeedsSetting. The largest angle is $\pi$ in the planned settings. "
           r"Table~\ref{tab:app-first} contains the ranges without new tuning. Values of $R^2$ shown as 1.000 are rounded.")
    table("tab_robustness.tex", cap, "tab:robustness", "llc" + "c" * 8, SETHEAD, body, size=r"\footnotesize", sep=4.5)


def tab_app_first():
    cap = (r"Settings that keep the learning rates of the main setting. The first four differ only in the map from the data to the angles, and all have 400 steps. "
           r"The third one is the main setting, repeated from Table~\ref{tab:robustness}. The last one has 1600 steps. Columns as in Table~\ref{tab:robustness}. "
           r"The main setting has \nSeeds{} seeds, the others \nSeedsSetting. All settings except the main one were added after its results were read.")
    table("tab_app_first.tex", cap, "tab:app-first", "llc" + "c" * 8, SETHEAD, [*setting_rows([*FIRSTSET[:2], ("", FOUR[2] + " (main)"), FIRSTSET[3]]), r"\midrule", *setting_rows([LONG])], size=r"\footnotesize", sep=4.5, pos="!htbp")


def tab_app_tests_settings():
    names = [("Add", "Additive model"), ("Pair", "Pairwise model"), ("Svm", "RBF SVM"), ("Wide", "Wide CNN"), ("Tanh", "Tanh network")]
    sets = PLANNED + [(c, lab + ", tuned") for c, lab in TUNEDSET] + [(c, f"{lab}, {OLDRATES}") for c, lab in FIRSTSET if c] + [(LONG[0], f"{LONG[1]}, {OLDRATES}")]
    rows = []
    for p in range(0, len(sets), 2):
        rows += [r"\midrule"] if p else []
        rows += [" & ".join([""] + [rf"\multicolumn{{4}}{{c}}{{{lab}}}" for _, lab in sets[p : p + 2]]) + r"\\", r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
                 "QCNN compared with" + r" & gap & more/less & $p$, all sets & $p$, \nUnits{} units" * 2 + r"\\", r"\midrule"]
        rows += [" & ".join([nm] + [rf"\medDiffAccQvs{m}{c} & \winsAccQvs{m}{c}/\lossesAccQvs{m}{c} & \pHolmAccQvs{m}{c} & \pUnitsAccQvs{m}{c}" for c, _ in sets[p : p + 2]]) + r"\\" for m, nm in names]
    k = rows.index(r"\midrule")
    cap = (r"Accuracy of the QCNN compared with other models in every setting. The additive model, the pairwise model, and the support vector machine (SVM) are fitted to the labels. "
           r"Gap is the median over the \nSets{} data sets of the test accuracy of the QCNN minus that of the other model, in percentage points, so a negative gap means that the QCNN is less accurate. "
           r"More/less counts the data sets where the QCNN is more or less accurate; ties make up the rest. $p$ is from two-sided Wilcoxon signed-rank tests over all data sets and over the \nUnits{} units that do not share series (Appendix A.1 of the paper), "
           r"with the Holm correction over the primary comparisons of the same setting, which are the accuracy comparisons and one comparison of $R^2$ "
           r"(seven in the main setting, where the matched CNN is included, and six in the others). "
           r"There is no correction across settings. Tuned means that the learning rates of the networks were chosen in that range, with 1600 steps.")
    table("tab_app_tests_settings.tex", cap, "tab:app-tests-settings", "l" + "cccc" * 2, rows[:k], rows[k + 1 :], size=r"\footnotesize", sep=4.5, pos="!htbp")


def tab_app_units():
    pre = ("pHolm", "pUnits", "pParts", "pFamilies")
    line = lambda c, lab: " & ".join([lab] + [rf"\{q}AccQvs{m}{c}" for m in ("Pair", "Add") for q in pre]) + r"\\"
    gap = r"\addlinespace"
    body = [group("Planned settings", 9), *[line(*q) for q in PLANNED], gap, group("Learning rates chosen in each range, 1600 steps", 9), *[line(*q) for q in TUNEDSET], gap,
            group("Learning rates of the main setting", 9), *[line(*q) for q in FIRSTSET if q[0]], line(*LONG)]
    n = r" & \nSets{} sets & \nUnits{} units & \nParts{} units & \nFamilies{} units"
    head = [r"& \multicolumn{4}{c}{QCNN against the pairwise model} & \multicolumn{4}{c}{QCNN against the additive model}\\", r"\cmidrule(lr){2-5}\cmidrule(l){6-9}", "Setting" + n * 2 + r"\\"]
    cap = (r"Do the tests depend on data sets that share their series? Corrected $p$-values of the accuracy comparison of the QCNN with the two low-order models fitted to the labels, for four ways to count the data sets. "
           r"\nSets{} sets: all data sets, as planned. \nUnits{} units: without PhalangesOutlinesCorrect, and with the mean of GunPointAgeSpan and GunPointMaleVersusFemale as one value. "
           r"\nParts{} units: PhalangesOutlinesCorrect stays, and its three parts are left out. \nFamilies{} units: one mean each for the four phalanx sets, the three GunPoint sets, and the two Ford sets.")
    table("tab_app_units.tex", cap, "tab:app-units", "l" + "c" * 8, head, body, size=r"\footnotesize", sep=4, pos="!htbp")


def main():
    warnings.simplefilter("error", pd.errors.PerformanceWarning)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    R, B, K = read("replacement_n12.csv"), read("baselines_n12.csv"), read("rocket_*.csv")
    M = seed_means(R)
    ok = main_replacement(M, R, B)
    A, maj, r = accuracy(B, K)
    T = tests()
    spectrum(read("spectrum_n12_*.csv"))
    truncation(read("truncation_n12_*.csv"))
    mechanism(read("mechanism_*.csv"))
    D = order_shares()
    margins(D)
    follow(D)
    unlabeled(D)
    control()
    theory()
    Ms, As = dict(n12=M), dict(n12=A)
    Rs, Bs = ({t: read(f"{q}_{t}.csv") for t in ("n12", *VARIANTS, *TUNED)} for q in ("replacement", "baselines"))
    unit_tests("n12", "", M, A)
    change("n12", "", M, A)
    fits("n12", "", B, A)
    for v in (*VARIANTS, *TUNED):
        Ms[v], As[v] = variant(v)
    common(Ms)
    across(R, B, Ms, As)
    edges()
    p = [n for n, v, _, _ in ROWS if v == PENDING]
    if p:
        sys.exit("a result file is missing or incomplete, nothing written; numbers without a value: " + ", ".join(p))
    learned(Ms, Bs, ok)
    failures(Rs, Ms, As)
    summary(As)

    for v, Q in Ms.items():
        if Q is None or not (RES / f"summary_{v}.json").exists():
            continue
        J = json.load(open(RES / f"summary_{v}.json"))
        assert v != "n12" or J["informative"] == ok
        for q in J["medians"]["all"]:
            m = Q.loc[(q["teacher"], q["surrogate"])]
            assert all(abs(m[c].median() - q[c]) < 1e-4 for c in ("r2", "agree", "kappa")), (v, q)
    for m in ("additive", "pairwise", "svm", "wide", "cnn", "mlp"):
        assert abs((A.qcnn - A[m]).median() - T.loc[f"acc qcnn - {m}", "median"]) < 1e-9
        assert abs(UNITP[("n12", 23, f"AccQvs{CODE[m]}")] - T.loc[f"acc qcnn - {m}", "p_holm"]) < 1e-12

    tab_replacement(M)
    tab_accuracy(A, maj, r, B, T)
    tab_app_replacement(M, "tab_app_replacement.tex", "tab:app-replacement", ["qcnn", "wide"], "the QCNN and the wide CNN")
    tab_app_replacement(M, "tab_app_replacement_other.tex", "tab:app-replacement-other", ["mlp", "cnn", "svm"], "the other models")
    tab_app_accuracy(A, maj, r, B)
    tab_app_data(B, R, K)
    tab_app_tests(T)
    tab_robustness()
    tab_app_first()
    tab_app_tests_settings()
    tab_app_units()

    tex = [rf"\newcommand{{\{n}}}{{{v}}}" for n, v, _, _ in ROWS]
    tex = "\n".join(tex) + "\n"
    assert tex.isascii() and "%" not in tex
    (OUT / "numbers.tex").write_text(tex, encoding="ascii", newline="\n")
    plain = lambda v: v.replace(r"\ensuremath{", "")[:-1] if v.startswith(r"\ensuremath") else v
    (OUT / "numbers_report.tsv").write_text("\n".join(["macro\tvalue\tsource\thow"] + [f"\\{n}\t{plain(v)}\t{s}\t{h}" for n, v, s, h in ROWS]) + "\n", encoding="utf-8", newline="\n")
    print(len(ROWS), "macros")


if __name__ == "__main__":
    main()
