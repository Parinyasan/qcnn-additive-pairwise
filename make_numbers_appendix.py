import importlib.metadata as md
import json
import os
import re
import subprocess
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
import psutil

if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS"):
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
NC = Path(__file__).resolve().parent
OUT = NC / "paper"
RES = NC / "results"
SLOW = OUT / "numbers_appB_slow.json"

import torch

torch.set_num_threads(1)
import run_mlp
import run_tuned
import run_ucr as r

KINDS = ["qcnn", "mlp", "cnn", "wide"]
WORD = {8: "Eight", 12: "Twelve", 16: "Sixteen"}
MAIN = set(re.findall(r"command\{\\([A-Za-z]+)\}", (OUT / "numbers.tex").read_text(encoding="ascii")))
ROWS = []


def put(name, value, source):
    assert re.fullmatch(r"[A-Za-z]+", name) and name not in {q[0] for q in ROWS} | MAIN, name
    ROWS.append((name, str(value), source))


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return rf"\ensuremath{{{m}\times10^{{{int(e)}}}}}"


def fast_against_statevector():
    from fastqcnn import FastQCNN
    from qcnnspec.circuits.qcnn import QCNN, QCNNConfig

    out = {}
    for n in (8, 12, 16):
        f_err, g_err, reps = 0.0, 0.0, 3 if n < 16 else 1
        for s in range(reps):
            m = QCNN(QCNNConfig(n_qubits=n, dtype="float64"), seed=s)
            f = FastQCNN(m)
            x = torch.as_tensor(np.random.default_rng(s).uniform(-3, 3, (4, n)))
            w = torch.as_tensor(np.random.default_rng(100 + s).normal(size=4))
            a, b = m(x), f(x)
            ga = torch.autograd.grad((w * a).sum(), list(m.conv_params))
            gb = torch.autograd.grad((w * b).sum(), list(m.conv_params))
            f_err = max(f_err, float((a - b).detach().abs().max()))
            g_err = max(g_err, max(float((u - v).abs().max()) for u, v in zip(ga, gb)))
        out[str(n)] = dict(value=f_err, grad=g_err, circuits=reps)
    return out


def random_circuits(n=8, reps=2000, w=4, seed=2026):
    from qcnnspec.circuits.gates import haar_unitary
    from spectrum import ptm

    rng = np.random.default_rng(seed)
    wt = {m: np.indices((4,) * m).astype(bool).sum(0) for m in (2, 4, 8)}
    letters = np.array([1.0, 0.0, 0.5, 0.5])
    meas = np.ones((1,) * n)
    for q in range(n):
        meas = meas * letters.reshape([4 if i == q else 1 for i in range(n)])
    E, K = np.zeros((reps, n + 1)), np.zeros(reps)
    for i in range(reps):
        a = np.zeros(4)
        a[3] = 1.0
        ts = [a, a.copy()]
        m = 1
        while m < n:
            m *= 2
            for c in (0, 1):
                t = np.zeros((4,) * m)
                t[tuple(slice(None) if q % 2 == 0 else 0 for q in range(m))] = ts[c]
                ts[c] = t
            pairs = ([(m - 1, 0)] + [(q, q + 1) for q in range(m - 3, 0, -2)] if m > 2 else []) + [(q, q + 1) for q in range(m - 2, -1, -2)]
            for p, q in pairs:
                T = ptm(haar_unitary(4, rng)).reshape(4, 4, 4, 4)
                for c in (0, 1):
                    ts[c] = np.moveaxis(np.tensordot(T, ts[c], ((2, 3), (p, q))), (0, 1), (p, q))
                ts[1] = np.where(wt[m] > w, 0.0, ts[1])
        E[i] = np.bincount(wt[n].ravel(), (ts[0] ** 2 * meas).ravel(), n + 1)
        K[i] = (ts[1] ** 2 * meas).sum()
    V = E[:, 1:].sum(1)

    def ratio(u):
        z = u.mean() / V.mean()
        return [float(z), float((u - z * V).std(ddof=1) / V.mean() / np.sqrt(reps))]

    return dict(n=n, reps=reps, w=w, V=[float(V.mean()), float(V.std(ddof=1) / np.sqrt(reps))],
                upto={str(k): ratio(E[:, 1 : k + 1].sum(1)) for k in (1, 2, 3, 4)}, kept=ratio(K))


def theorem_script():
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable, "-B", str(NC / "check_theorem.py")], capture_output=True, text=True, env=env, cwd=str(OUT))
    done, failed = map(int, re.search(r"(\d+) checks, (\d+) failed", p.stdout).groups())
    return dict(checks=done, failed=failed)


def range_proposition(cases=1500, seed=11):
    from itertools import product
    from math import factorial

    from qcnnspec.circuits.gates import haar_unitary

    rng = np.random.default_rng(seed)
    n = 4
    sig = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    subsets = list(product((0, 1), repeat=n))

    def on(U, p, q):
        T = np.tensordot(U.reshape(2, 2, 2, 2), np.eye(2**n, dtype=complex).reshape((2,) * n + (2**n,)), ((2, 3), (p, q)))
        return np.moveaxis(T, (0, 1), (p, q)).reshape(2**n, 2**n)

    def observable(kind):
        if kind == "any":
            U = haar_unitary(2**n, rng)
            return (U * np.sign(rng.normal(size=2**n))) @ U.conj().T
        a = haar_unitary(4, rng)
        g = [a] * 4 + [haar_unitary(4, rng)] if kind == "shared" else [haar_unitary(4, rng) for _ in range(5)]
        V = on(g[4], 0, 2) @ on(g[3], 3, 0) @ on(g[2], 1, 2) @ on(g[1], 2, 3) @ on(g[0], 0, 1)
        return V.conj().T @ np.kron(sig[2], np.eye(8)) @ V

    def states(x, axis, start):
        G = np.tensordot(axis, sig, 1)
        v = np.stack([(np.cos(t / 2) * np.eye(2) - 1j * np.sin(t / 2) * G) @ start for t in x])
        return v[:, :, None] * v[:, None].conj()

    def table(O, R):
        T = O.reshape((2,) * (2 * n))
        for i, r in enumerate(R):
            T = np.moveaxis(np.tensordot(r, T, ((1, 2), (n, 0)) if i == 0 else ((1, 2), (n, i))), 0, i)
        return T.real

    def variances(F, P):
        out = np.zeros(2**n)
        W = P[0][:, None, None, None] * P[1][:, None, None] * P[2][:, None] * P[3]
        for j, S in enumerate(subsets):
            h = F
            for i in range(n):
                m = np.expand_dims(np.tensordot(h, P[i], (i, 0)), i)
                h = h - m if S[i] else np.broadcast_to(m, h.shape)
            out[j] = (W * h**2).sum()
        return out

    size = np.array([sum(S) for S in subsets])
    top = dict(cases=cases, subset=0.0, order=0.0, variance=0.0)
    rx, zero = np.array([1.0, 0, 0]), np.array([1, 0], complex)
    for c in range(cases):
        O = observable(("independent", "shared", "any")[c % 3])
        spread = 10 ** rng.uniform(-1.5, 1)
        X = [spread * rng.normal(size=rng.integers(2, 5)) + rng.uniform(-4, 4) for _ in range(n)]
        P = [rng.dirichlet(np.full(len(x), 0.6)) for x in X]
        R = []
        for x in X:
            a, v = rng.normal(size=3), rng.normal(size=2) + 1j * rng.normal(size=2)
            R.append(states(x, *((rx, zero) if c % 2 else (a / np.linalg.norm(a), v / np.linalg.norm(v)))))
        E = variances(table(O, R), P)
        v = np.array([1 - np.linalg.norm(p @ np.einsum("aij,mji->ma", sig, r).real) ** 2 for p, r in zip(P, R)])
        var = np.array([p @ (x - p @ x) ** 2 for p, x in zip(P, X)])
        b = np.array([np.prod(v[np.array(S, bool)]) for S in subsets])
        e = np.bincount(size, E, n + 1)[1:]
        f = np.array([v.sum() ** k / factorial(k) for k in range(1, n + 1)])
        assert (E <= b * (1 + 1e-9) + 1e-14).all() and (e <= f * (1 + 1e-9) + 1e-14).all() and (v <= var * (1 + 1e-9) + 1e-14).all()
        top["subset"] = max(top["subset"], float((E[1:] / b[1:])[b[1:] > 1e-12].max(initial=0)))
        top["order"] = max(top["order"], float((e / f)[f > 1e-12].max(initial=0)))
        top["variance"] = max(top["variance"], float((v / var)[var > 1e-12].max(initial=0)))
    slopes = {1: [], 2: []}
    for c in range(60):
        O = observable(("independent", "shared")[c % 2])
        Y = [rng.uniform(-1, 1, 3) for _ in range(n)]
        P = [rng.dirichlet(np.ones(3)) for _ in range(n)]
        share = {}
        for t in (0.02, 0.01):
            e = np.bincount(size, variances(table(O, [states(t * y, rx, zero) for y in Y]), P), n + 1)
            share[t] = {k: e[k + 1 :].sum() / e[1:].sum() for k in slopes}
        for k in slopes:
            slopes[k].append(float(np.log2(share[0.02][k] / share[0.01][k])))
    top["slopes"] = {str(k): [min(u), float(np.median(u)), max(u)] for k, u in slopes.items()}
    return top


S = json.loads(SLOW.read_text(encoding="utf-8")) if SLOW.exists() and "--slow" not in sys.argv else {}
for key, fun in (("fast", fast_against_statevector), ("mc", random_circuits), ("theorem", theorem_script), ("range", range_proposition)):
    if key not in S:
        S[key] = fun()
        print(key, S[key], flush=True)
        SLOW.write_text(json.dumps(S, indent=1), encoding="utf-8")

src = "fastqcnn.py against the statevector code, double precision, 4 inputs per circuit"
for n, d in S["fast"].items():
    put(f"fastErrValue{WORD[int(n)]}", sci(d["value"]), src)
    put(f"fastErrGrad{WORD[int(n)]}", sci(d["grad"]), src)
put("fastErrMax", sci(max(max(d["value"], d["grad"]) for d in S["fast"].values())), src)
put("fastCircuitsSmall", S["fast"]["8"]["circuits"], src)
M = S["mc"]
src = f"{M['reps']} random circuits with independent Haar gates, N = {M['n']}"
put("mcCircuits", M["reps"], src)
put("mcVar", f"{1e3 * M['V'][0]:.2f}", src + ", mean output variance times 1000")
put("mcVarSe", f"{1e3 * M['V'][1]:.2f}", src + ", standard error times 1000")
for k, w in zip("1234", ("One", "Two", "Three", "Four")):
    put(f"mcUpTo{w}", f"{M['upto'][k][0]:.4f}", src + f", share of orders at most {k}")
    put(f"mcUpTo{w}Se", f"{M['upto'][k][1]:.4f}", src + ", standard error (delta method)")
put("mcKept", f"{M['kept'][0]:.4f}", src + f", kept share at cutoff {M['w']}")
put("mcKeptSe", f"{M['kept'][1]:.4f}", src + ", standard error (delta method)")
assert S["theorem"]["failed"] == 0
put("thChecks", S["theorem"]["checks"], "check_theorem.py, number of checks, none failed")

src = "range_proposition in make_numbers_appendix.py, exact finite sums, N = 4"
put("rangeCases", S["range"]["cases"], src + ", number of random cases")
put("rangeRatioMax", f"{S['range']['subset']:.2f}", src + ", largest ratio of E f_S^2 to the product of the v_i")
for k, w in (("1", "One"), ("2", "Two")):
    put(f"rangeSlope{w}", f"{S['range']['slopes'][k][1]:.2f}", src + f", median exponent of t in the share of the orders above {k}, t from 0.02 to 0.01")

U = pd.read_csv(NC / "ucr_binary_table.csv")
ab = U[(U.train >= 50) & (U.rows_with_nan == 0)]
src = "ucr_binary_table.csv"
put("nUcrTwoClass", len(U), src)
put("nUcrPassAB", len(ab), src + ", rules (a) and (b)")
dup = ab[ab.test_rows_also_in_train > 0.05 * ab.test]
assert sorted(dup.name) == ["PowerCons", "WormsTwoClass"]
assert sorted(set(ab.name) - set(dup.name) - set(r.dataset_list())) == ["GunPointOldVersusYoung"]
D, SEC, N_RUNS = [], {k: [] for k in KINDS}, 0
for name in r.dataset_list():
    d = np.load(RES / "n12" / name / "data.npz")
    rec = dict(name=name, n=len(d["xa"]), sd=d["xa"].std(), **json.loads(str(d["info"])))
    for k in KINDS:
        rec[k] = json.loads((RES / f"n12/{name}/lr_{k}.json").read_text())["lr"]
        for f in sorted((RES / "n12" / name).glob(f"{k}_s*.npz")):
            SEC[k].append(json.loads(str(np.load(f)["meta"]))["seconds"])
            N_RUNS += 1
    D.append(rec)
D = pd.DataFrame(D)
src = "results/n12/*/data.npz"
put("nSetsCap", int((U.set_index("name").loc[D.name, "train"] > r.CAP).sum()), "data sets with more than 500 training series")
put("nSetsBelowPair", int((D.n < 2 * 12**2 + 1).sum()), "training parts with fewer series than the pairwise model has coefficients, N = 12")
put("nSetsClipped", int((D.clipped > 0).sum()), src)
put("clipMaxPct", f"{np.ceil(1000 * D.clipped.max()) / 10:.1f}", src + ", largest share of clipped test values, percent, rounded up")
put("angleSdMin", f"{D.sd.min():.2f}", src + f", smallest standard deviation of the training angles ({D.name[D.sd.idxmin()]})")
put("angleSdMax", f"{D.sd.max():.2f}", src + f", largest standard deviation of the training angles ({D.name[D.sd.idxmax()]})")
put("nRunsMain", N_RUNS, "number of stored runs in results/n12")
for k, w in (("qcnn", "Q"), ("wide", "Wide")):
    put(f"medSeconds{w}", f"{np.median(SEC[k]):.0f}", "median wall-clock seconds of one training run, meta of results/n12")
P = pd.concat(pd.read_csv(RES / f"spectrum_n12_{i}.csv") for i in (0, 1))
put("nCircuitsChecked", int((P.when == "final").sum()), "spectrum.py, trained circuits compared with stored outputs")
put("nCircuitsInit", P[P.when == "init"].variance.round(12).nunique(), "spectrum.py, different circuits before training")

def spread(x):
    return x.std(), float((1 - np.cos(x).mean(0) ** 2 - np.sin(x).mean(0) ** 2).sum())


TAGS = dict(quarter="Quarter", half="Half", n12="Main", rank="Rank", n16="Sixteen")
for tag, w in TAGS.items():
    q = np.array([spread(r.load(name, 16)[0] if tag == "n16" else np.load(RES / tag / name / "data.npz")["xa"]) for name in r.dataset_list()])
    src = f"training angles of the setting {tag}"
    put(f"sdMin{w}", f"{q[:, 0].min():.2f}", src + ", smallest standard deviation over the data sets")
    put(f"sdMax{w}", f"{q[:, 0].max():.2f}", src + ", largest standard deviation over the data sets")
    put(f"sMean{w}", f"{q[:, 1].mean():.2f}", src + ", mean over the data sets of s = sum of v_i")
COUNT = {t: len(list((RES / t).glob("*/*_s*.npz"))) for t in ("quarter", "half", "rank", "long", "n16", *(f"tuned_{q}" for q in run_tuned.RANGES))}
full = 3 * 3 * len(r.dataset_list())
assert set(COUNT.values()) == {full}, COUNT
put("nRunsSetting", full, "stored runs in each of results/{quarter,half,rank,long}")
put("nRunsSixteen", full, "stored runs in results/n16")
put("nRunsTuned", 4 * full, "stored runs in the four folders results/tuned_*")
put("nSeedsSetting", len(list((RES / "half/Yoga").glob("qcnn_s*.npz"))), "seeds in every setting other than the main one")
SECT = {k: [] for k in run_tuned.GRID}
TUNED = {k: [] for k in run_tuned.GRID}
for t in run_tuned.RANGES:
    for name in r.dataset_list():
        d, e = np.load(RES / f"tuned_{t}/{name}/data.npz"), np.load(RES / f"{t}/{name}/data.npz")
        assert all(np.array_equal(d[q], e[q]) for q in ("xa", "ya", "xb", "yb")), (t, name)
        for k in TUNED:
            rec = json.loads((RES / f"tuned_{t}/{name}/lr_{k}.json").read_text())
            assert sorted(map(float, rec["grid"])) == sorted(run_tuned.GRID[k])
            TUNED[k].append(rec["lr"])
            for f in (RES / f"tuned_{t}/{name}").glob(f"{k}_s*.npz"):
                m = json.loads(str(np.load(f)["meta"]))
                assert (m["lr"], m["steps"]) == (rec["lr"], run_tuned.STEPS), f
                SECT[k].append(m["seconds"])
put("nStepsTuned", run_tuned.STEPS, "run_tuned.py, training steps of the tuned runs")
for k, w in (("qcnn", "Q"), ("wide", "Wide")):
    put(f"medSeconds{w}Tuned", f"{np.median(SECT[k]):.0f}", "median wall-clock seconds of one training run, meta of results/tuned_*")
files = [RES / "unlabeled.csv"] + [RES / f"unlabeled_tuned_{t}.csv" for t in run_tuned.RANGES]
Q = pd.concat(map(pd.read_csv, files)).pivot_table(index=["tag", "name"], columns="fit", values="n_fit")
q = Q["train+unlabeled"] - Q["train"]
assert q.groupby("name").nunique().max() == 1
put("nExtraMin", int(q.min()), "results/unlabeled*.csv, smallest number of extra inputs without labels")
put("nExtraMax", int(q.max()), "results/unlabeled*.csv, largest number of extra inputs without labels")

O = pd.concat(map(pd.read_csv, [RES / "order_shares.csv"] + [RES / f"tuned_order_shares_{t}.csv" for t in run_tuned.RANGES]))
src = "results/order_shares.csv, results/tuned_order_shares_*.csv"
want = {t: 2 * 23 * (10 if t == "n12" else 3) for t in ("quarter", "half", "n12", "rank", "long", *(f"tuned_{q}" for q in run_tuned.RANGES))}
assert O.groupby("setting").size().to_dict() == want
put("nCircuitsMarg", len(O), src + ", circuits before and after training in the nine settings with N = 12")
for k, w in enumerate(("One", "Two", "Three", "Four"), 1):
    put(f"margRatio{w}", f"{(O[f'E{k}'] / O[f'B{k}']).max():.1g}", src + f", largest ratio of the variance of order {k} to e_{k}(v)")

A = pd.concat(pd.read_csv(NC / f"control/mechanism_first_{i}.csv") for i in (0, 1))
A = A[(A.inputs == "uniform") & (A.when == "final") & (A.order == 2)]
B = P[(P.when == "final") & P.seed.isin(A.seed.unique())].copy()
B["share"] = (B.E1 + B.E2) / B[[f"E{k}" for k in range(1, 13)]].sum(axis=1)
assert len(A) == len(B) == A.seed.nunique() * 23
put("nSeedsFirstMech", A.seed.nunique(), "control/mechanism_first_*.csv, seeds")
put("firstFitUnifPair", f"{A.groupby('name').r2.mean().median():.2f}", "control/mechanism_first_*.csv, trained circuits, uniform inputs: median over data sets of the seed-mean R^2 of pairwise fits to 1000 inputs")
put("firstExactUnifPair", f"{B.groupby('name').share.mean().median():.2f}", "results/spectrum_n12_*.csv, same circuits: median over data sets of the seed-mean exact share of the orders at most 2")

for pkg, w in (("torch", "Torch"), ("numpy", "Numpy"), ("scipy", "Scipy"), ("scikit-learn", "Sklearn")):
    put(f"ver{w}", md.version(pkg).split("+")[0], "installed version")
put("verPython", sys.version.split()[0], "installed version")

NAME = dict(qcnn="QCNN", mlp="Tanh network", cnn="Matched CNN", wide="Wide CNN")
HID = dict(qcnn="4 stages, scale, bias", mlp="1 hidden layer, {} units",
           cnn="4 convolutions, {} channels", wide="4 convolutions, {} channels")
L = [r"\begin{table}[t]",
     r"\caption{Trained networks. The parameter counts include the scale and the bias of the QCNN. The last two columns give the learning rates that were tried and, in parentheses, how often each was chosen: in the main setting for each of the \nSets{} data sets, and with new tuning for each data set in each of the four input ranges.}\label{tab:app-models}",
     r"\centering\smallskip", r"\footnotesize\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}llccll@{}}", r"\toprule",
     r"& & \multicolumn{2}{c}{Parameters} & \multicolumn{2}{c}{Learning rates (times chosen)}\\", r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
     r"Network & Layers ($N=12$) & $N=12$ & $N=16$ & main setting & tuned in each range\\", r"\midrule"]
for k in KINDS:
    m = {n: r.build(k, n, 0)[0] for n in (12, 16)}
    c = {n: r.count_params(m[n]) for n in m}
    width = dict(mlp=lambda q: q.a.out_features, cnn=lambda q: q.features[0].out_channels, wide=lambda q: q.features[0].out_channels).get(k, lambda q: "")(m[12])
    used = ", ".join(f"{lr:g} ({int((D[k] == lr).sum())})" for lr in r.LRS[k])
    again = ", ".join(f"{lr:g} ({TUNED[k].count(lr)})" for lr in run_tuned.GRID[k]) if k in TUNED else "--"
    L.append(f"{NAME[k]} & {HID[k].format(width)} & {c[12]} & {c[16] if k != 'cnn' else '--'} & {used} & {again}" + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tables").mkdir(exist_ok=True)
(OUT / "tables/tab_app_models.tex").write_text("\n".join(L) + "\n", encoding="ascii", newline="\n")
(OUT / "numbers_appB.tex").write_text("".join(f"\\newcommand{{\\{a}}}{{{b}}}\n" for a, b, _ in ROWS), encoding="ascii", newline="\n")
(OUT / "numbers_appB_report.tsv").write_text("macro\tvalue\tsource\n" + "".join("\t".join(q) + "\n" for q in ROWS), encoding="ascii", newline="\n")
print("\n".join("\t".join(q) for q in ROWS))
