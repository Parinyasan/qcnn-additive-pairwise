import math
import os
import re
import sys

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from make_numbers import HERE, OUT, RANGES, SHORT, order_shares, read, seed_means
from matplotlib.lines import Line2D

FIGS = OUT / "figs"
MM = 1 / 25.4
ADD, PAIR = "#d95f1e", "#257de0"
INK, INK2, GRID, AXIS = "#191919", "#555555", "#e4e4e4", "#a8a8a8"
FILL, FILLINK = [ADD, PAIR, "#767676", "#b9b9b9", "#dedede"], ["white", "white", "white", INK, INK]
FS = 8.5
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "mathtext.fontset": "custom",
    "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "font.size": FS, "axes.labelsize": FS,
    "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS, "axes.edgecolor": AXIS, "axes.linewidth": 0.7,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "legend.frameon": False, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3, "ytick.major.size": 3})
MARK = {1: dict(marker="o", mfc="white", mec=ADD, mew=1.3, ms=5.2), 2: dict(marker="o", mfc=PAIR, mec="white", mew=0.5, ms=6.0)}
KEY = [Line2D([], [], ls="", label=lab, **MARK[k]) for k, lab in ((1, "additive replacement"), (2, "pairwise replacement"))]


def save(fig, k):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"Figure_{k}.pdf", metadata=dict(Title=f"Figure {k}", Author="", Creator="", CreationDate=None))
    plt.close(fig)
    print(f"Figure_{k}.pdf", flush=True)


def panel(ax, s, dx=0.0, dy=4):
    ax.annotate(s, (dx, 1), xycoords="axes fraction", xytext=(0, dy), textcoords="offset points", fontweight="bold", fontsize=9.5, ha="left", va="bottom")


def variance(stages=9):
    A0, A1, out = np.array([[1.0]]), np.array([[1.0 / 3]]), []
    for _ in range(stages):
        out.append((2 * (A1 * A0.T).sum() + 3 * (A1 * A1.T).sum()) / 5)
        D = len(A0)
        act5, ina = (A1 @ A0 + A0 @ A1 + 3 * A1 @ A1) / 25, A0 @ A0
        A0, A1 = np.block([[ina, np.zeros((D, D))], [5 * act5, np.zeros((D, D))]]), np.block([[act5, ina / 5 + 3 * act5], [act5, 4 * act5]])
    return 2 ** np.arange(1, stages + 1), np.array(out)


def shares():
    t = (HERE / "theorem_shares.txt").read_text()
    t = t[t.index(r"\label{tab:thm-shares}"):]
    row = lambda key: np.array([float(x) for x in re.search(re.escape(key) + r"\s*&(.*?)\\\\", t).group(1).split("&")])
    names = ["$8$", "$16$", "$32$", "$64$", "$128$", r"$\ge512$"]
    C = np.array([row(k) for k in names])
    bound = row("bound")[3]
    parts = np.column_stack([C[:, 0], np.diff(C[:, :4], axis=1), 1 - C[:, 3]])
    lam = (131 + 3 * math.sqrt(1209)) / 1250
    alpha = -math.log2(lam)
    N, V = variance()
    known = [1.0624, 2.0678, 2.6305, 2.5829, 2.5075, 2.4868, 2.4823, 2.4814, 2.4812]
    assert np.abs(V / lam ** np.arange(1, 10) - known).max() < 6e-5

    return C, bound, parts, alpha, N, V


def fig2():
    C, bound, parts, *_ = shares()
    fig, a = plt.subplots(figsize=(130 * MM, 74 * MM))
    x = np.arange(len(C))
    lab = ["1 (additive)", "2 (pairwise)", "3", "4", "5 and higher"]
    lo = np.zeros(len(C))
    for j in range(5):
        a.bar(x, parts[:, j], 0.72, bottom=lo, color=FILL[j], edgecolor="white", linewidth=1.2, zorder=2)
        for i in range(len(C)):
            if j < 4:
                y = lo[i] + parts[i, j] / 2 if j < 3 else min(lo[i] + parts[i, j] / 2, bound - 0.045)
                a.text(i, y, f"{parts[i, j]:.2f}", ha="center", va="center", color=FILLINK[j], fontsize=FS, zorder=4)
        a.annotate(lab[j], (len(C) - 0.64, lo[-1] + parts[-1, j] / 2), xytext=(5, 0), textcoords="offset points", ha="left", va="center", annotation_clip=False)
        lo += parts[:, j]
    a.axhline(bound, color=INK, lw=1.3, ls=(0, (4, 2.2)), zorder=3)
    a.annotate(f"proved for every $N=2^L$: orders 1 to 4 carry at least {bound:.3f}", (-0.4, 1.0), xytext=(0, 4), textcoords="offset points", ha="left", va="bottom", annotation_clip=False)
    a.annotate("order", (len(C) - 0.64, 1.0), xytext=(5, 4), textcoords="offset points", ha="left", va="bottom", annotation_clip=False, color=INK2)
    a.set(xlim=(-0.5, len(C) - 0.5), ylim=(0, 1), xlabel="number of inputs $N$", ylabel="share of expected output variance", yticks=np.arange(0, 1.01, 0.2))
    a.set_xticks(x, ["8", "16", "32", "64", "128", "\u2265512"])
    a.tick_params(axis="x", length=0)
    fig.subplots_adjust(left=0.105, right=0.825, bottom=0.155, top=0.92)
    save(fig, 2)


def figS1():
    *_, alpha, N, V = shares()
    fig, b = plt.subplots(figsize=(110 * MM, 74 * MM))
    g = np.geomspace(1.7, 600, 50)
    b.fill_between(g, 1.06 * g**-alpha, 2.64 * g**-alpha, color="#d9d9d9", lw=0, zorder=1)
    b.loglog(N, V, ls="-", lw=1.3, color=INK, marker="o", ms=5, mec="white", mew=0.7, zorder=3)
    b.set_xticks(N, [str(n) for n in N])
    b.minorticks_off()
    b.set(xlim=(1.7, 600), xlabel="number of inputs $N$", ylabel="expected output variance $V$", ylim=(3e-7, 1))
    b.set_yticks([1e-6, 1e-4, 1e-2, 1])
    b.grid(axis="y")
    b.annotate("exact values", (N[4], V[4]), xytext=(13, 12), textcoords="offset points", ha="left", va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7, shrinkB=3))
    b.annotate("proved range\n" + r"$1.06\,N^{-2.41}$ to $2.64\,N^{-2.41}$", (6.2, 1.15 * 6.2**-alpha), xytext=(0.04, 0.055), textcoords="axes fraction", ha="left", va="bottom",
               arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7, relpos=(0.22, 1), shrinkB=0))
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.155, top=0.97)
    save(fig, "S1")


def fig3():
    M = seed_means(read("replacement_n12.csv")).r2
    order = M.loc[("qcnn", 2)].dropna().sort_values().index
    y = np.arange(len(order))
    fig, ax = plt.subplots(1, 3, figsize=(190 * MM, 118 * MM), sharey=True, gridspec_kw=dict(wspace=0.09))
    for a, t in zip(ax, ("qcnn", "mlp", "wide")):
        v = {k: M.loc[(t, k)].reindex(order).to_numpy() for k in (1, 2)}
        a.hlines(y, np.minimum(v[1], v[2]), np.maximum(v[1], v[2]), color="#c4c4c4", lw=1.6, zorder=1)
        for k, col in ((1, ADD), (2, PAIR)):
            a.plot(v[k], y, ls="", zorder=3, **MARK[k])
            med = np.nanmedian(v[k])
            a.axvline(med, color=col, lw=1.1, ls=(0, (4, 2.2)), zorder=0)
            a.annotate(f"{med:.2f}", (med, len(y) - 0.4), xytext=(2 if k == 1 else -2, 1), textcoords="offset points", ha="right" if k == 1 else "left", va="bottom", annotation_clip=False)
        a.set(xlim=(0, 1.03), ylim=(-0.7, len(y) - 0.4), xticks=np.arange(0, 1.01, 0.2))
        a.grid(axis="y")
        a.tick_params(axis="y", length=0)
        a.spines["left"].set_visible(False)
        assert np.nanmin([v[1], v[2]]) > 0
    ax[1].set_xlabel("$R^2$ of the replacement on test inputs")
    ax[0].set_yticks(y, [SHORT.get(s, s) for s in order])
    for a, s, t in zip(ax, ("(a)", "(b)", "(c)"), ("QCNN", "tanh network", "wide CNN")):
        a.annotate(s, (0, 1), xycoords="axes fraction", xytext=(0, 14), textcoords="offset points", fontweight="bold", fontsize=9.5, va="bottom")
        a.annotate(t + " replaced", (0, 1), xycoords="axes fraction", xytext=(16, 14), textcoords="offset points", fontsize=9.5, va="bottom")
    fig.legend(handles=KEY + [Line2D([], [], color=INK2, lw=1.1, ls=(0, (4, 2.2)), label="median over data sets")], loc="lower center", ncol=3, bbox_to_anchor=(0.56, 0.0), handletextpad=0.5, columnspacing=2.2)
    fig.subplots_adjust(left=0.175, right=0.985, bottom=0.145, top=0.915)
    save(fig, 3)


def fig4():
    T = [f"tuned_{t}" for t in RANGES]
    D = order_shares()
    M = {t: seed_means(read(f"replacement_{t}.csv")).r2 for t in T}
    A = pd.DataFrame({t: read(f"baselines_{t}.csv").pivot_table(index="name", columns="model", values="acc", aggfunc="mean").mean() for t in T})
    U, U0 = extra_inputs(T), extra_inputs(T, "train")
    x = np.arange(4)
    shape = dict(qcnn=dict(marker="D", ms=6.0), mlp=dict(marker="^", ms=7.0), wide=dict(marker="s", ms=5.8))
    line = dict(qcnn=dict(ls="-", lw=2.0), mlp=dict(ls=(0, (4, 1.8)), lw=1.5), wide=dict(ls=(0, (1.2, 1.2)), lw=1.7))
    dodge = dict(qcnn=-0.21, mlp=0.0, wide=0.21)
    tint = {ADD: "#efbd9f", PAIR: "#9dc5f2"}
    fig = plt.figure(figsize=(190 * MM, 158 * MM))
    ax = [fig.add_axes(r) for r in ([0.072, 0.64, 0.425, 0.315], [0.56, 0.64, 0.425, 0.315], [0.072, 0.09, 0.325, 0.345], [0.60, 0.09, 0.385, 0.345])]

    for a, k, ttl in ((ax[0], 1, "additive replacement"), (ax[1], 2, "pairwise replacement")):
        col = (ADD, PAIR)[k - 1]
        for z, t in enumerate(("wide", "mlp", "qcnn")):
            med, lo, hi = (np.array([M[v].loc[(t, k)].quantile(p) for v in T]) for p in (0.5, 0.25, 0.75))
            assert lo.min() > 0
            u = x + dodge[t]
            a.vlines(u, lo, hi, color=tint[col], lw=1.3, zorder=2)
            a.plot(u[:3], med[:3], color=col, zorder=3 + z, **line[t])
            a.plot(u, med, ls="", mfc=col, mec="white", mew=0.7, zorder=6 + z, **shape[t])
            if k == 2:
                a.vlines(u + 0.11, U0[t], U[t], color=col, lw=1.0, zorder=4)
                a.plot(u + 0.11, U0[t], ls="", marker="_", ms=6.5, mec=col, mew=1.3, zorder=4)
                a.plot(u + 0.11, U[t], ls="", mfc="white", mec=col, mew=1.1, zorder=5 + z, **dict(shape[t], ms=shape[t]["ms"] - 1.0))
        for t, (u, v) in ((dict(QCNN=(0.4, 1.055), tanh=(1.52, 0.735), wide=(0.72, 0.60)), dict(QCNN=(0.4, 1.055), tanh=(1.5, 0.838), wide=(0.72, 0.695)))[k - 1]).items():
            a.text(u, v, dict(QCNN="QCNN", tanh="tanh\nnetwork", wide="wide CNN")[t], ha="center", va="center", linespacing=0.95, zorder=1, bbox=dict(fc="white", ec="none", pad=0.6))
        a.set(xlim=(-0.45, 3.5), ylim=(0, 1.1), yticks=np.arange(0, 1.01, 0.2))
        a.grid(axis="y")
        a.annotate(ttl, (0, 1), xycoords="axes fraction", xytext=(16, 6), textcoords="offset points", fontsize=9.5, va="bottom")
    ax[0].set_ylabel("$R^2$ on test inputs")

    b = ax[2]
    G = D[D.when == "final"].groupby(["setting", "name"])[[f"p{j}" for j in range(1, 6)]].mean().groupby("setting").mean().loc[T].to_numpy()
    assert np.allclose(G.sum(1), 1)
    lo = np.zeros(4)
    for j in range(5):
        b.bar(x, G[:, j], 0.66, bottom=lo, color=FILL[j], edgecolor="white", linewidth=1.2, zorder=2)
        for i in range(4):
            if G[i, j] >= 0.058:
                b.text(i, lo[i] + G[i, j] / 2, f"{G[i, j]:.2f}", ha="center", va="center", color=FILLINK[j], zorder=4)
        lo += G[:, j]
    mid = np.cumsum(G[-1]) - G[-1] / 2
    pos = mid.copy()
    gap = 0.09
    pos[4] = max(pos[4], 0.975)
    for j in (3, 2, 1, 0):
        pos[j] = min(pos[j], pos[j + 1] - gap)
    for j, lab in enumerate(("1 (additive)", "2 (pairwise)", "3", "4", "5 and higher")):
        b.annotate(lab, (3.35, mid[j]), xytext=(3.56, pos[j]), textcoords="data", ha="left", va="center", annotation_clip=False,
                   arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=1, shrinkB=0))
    b.annotate("order", (3.56, 1.0), xytext=(0, 7), textcoords="offset points", ha="left", va="bottom", annotation_clip=False, color=INK2)
    b.set(xlim=(-0.45, 3.45), ylim=(0, 1), yticks=np.arange(0, 1.01, 0.2), ylabel="share of output variance")

    c = ax[3]
    st = dict(pairwise=dict(color=PAIR, ls="-", lw=1.8, marker="o", ms=6.6), additive=dict(color=ADD, ls="-", lw=1.8, marker="o", ms=6.6))
    st.update({t: dict(color=INK if t == "qcnn" else INK2, **line[t], **shape[t]) for t in shape})
    side = dict(pairwise=0.0, additive=-0.21, wide=0.26, mlp=0.13, qcnn=0.0)
    for z, m in enumerate(("additive", "wide", "mlp", "pairwise", "qcnn")):
        q = st[m]
        c.plot((x + side[m])[:3], A.loc[m, T[:3]], color=q["color"], ls=q["ls"], lw=q["lw"], zorder=3 + z)
        c.plot(x + side[m], A.loc[m, T], ls="", marker=q["marker"], ms=q["ms"], mfc=q["color"], mec="white", mew=0.7, zorder=8 + z)
    for t, u, v in (("pairwise model", 0.42, 0.8075), ("additive model", 0.075, 0.7625), ("wide CNN", 1.34, 0.7834), ("tanh network", 1.38, 0.7395), ("QCNN", 1.08, 0.6945)):
        c.text(u, v, t, ha="center", va="center", zorder=1)
    c.set(xlim=(-0.5, 3.6), ylim=(0.65, 0.82), yticks=np.arange(0.65, 0.801, 0.05), ylabel="mean test accuracy")
    c.grid(axis="y")

    for a in ax:
        a.set_xticks(x, [""] * 4)
        a.tick_params(axis="x", length=0)
        for i, s in enumerate((r"$\pi/4$", r"$\pi/2$", r"$\pi$", "evenly\nspread")):
            a.annotate(s, (i, 0), xycoords=("data", "axes fraction"), xytext=(0, -4 if i == 3 else -11), textcoords="offset points",
                       ha="center", va="top" if i == 3 else "baseline", annotation_clip=False)
        a.axvline(2.5, color=AXIS, lw=0.8, ls=(0, (1, 2)), zorder=0.5)
        a.annotate("input range (largest training angle)", (0.5, 0), xycoords="axes fraction", xytext=(0, -29), textcoords="offset points", ha="center", va="top", annotation_clip=False)
    for a, l, ttl in zip(ax, ("(a)", "(b)", "(c)", "(d)"), (None, None, "trained QCNNs, independent inputs", "accuracy")):
        panel(a, l, 0, 6)
        if ttl:
            a.annotate(ttl, (0, 1), xycoords="axes fraction", xytext=(16, 6), textcoords="offset points", fontsize=9.5, va="bottom")
    h = [Line2D([], [], color=INK, mfc=INK, mec="white", mew=0.7, **line[t], **shape[t]) for t in ("qcnn", "mlp", "wide")]
    h.append(tuple(Line2D([], [], ls="", mfc="white", mec=INK, mew=1.1, **dict(shape[t], ms=shape[t]["ms"] - 1.0)) for t in ("qcnn", "mlp", "wide")))
    from matplotlib.legend_handler import HandlerTuple
    fig.legend(h, ["QCNN", "tanh network", "wide CNN", "in (b): fitted with extra unlabeled inputs"], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.5)},
               loc="center", ncol=4, bbox_to_anchor=(0.53, 0.513), handletextpad=0.6, columnspacing=2.0, handlelength=2.8)
    save(fig, 4)


def extra_inputs(tags, fit="train+unlabeled"):
    out = {t: [] for t in ("qcnn", "mlp", "wide")}
    for tag in tags:
        C = read(f"replacement_{tag}.csv").query("surrogate == 1 and teacher_const == 0")[["name", "teacher", "seed"]]
        U = pd.read_csv(HERE / f"results/unlabeled_{tag}.csv").query("order == 2 and fit == @fit").merge(C, on=["name", "teacher", "seed"])
        m = U.groupby(["teacher", "name"]).r2.mean().groupby("teacher").median()
        for t in out:
            out[t].append(m[t])
    return out


def fig5():
    B = read("baselines_n12.csv")
    A = B.pivot_table(index="name", columns="model", values="acc", aggfunc="mean")
    sd = B[B.model == "qcnn"].groupby("name").acc.std()
    fig, ax = plt.subplots(1, 2, figsize=(190 * MM, 92 * MM), sharey=True, gridspec_kw=dict(wspace=0.1))
    tags = {"additive": dict(Wine=(0, 9), Strawberry=(0, 9), Ham=(0, 9)),
            "pairwise": dict(Wine=(0, 9), Strawberry=(0, 9), MiddlePhalanxOutlineCorrect=(0, -10), Ham=(0, -10))}
    for a, m, col, s in zip(ax, ("additive", "pairwise"), (ADD, PAIR), ("(a)", "(b)")):
        lo, hi = 0.45, 1.02
        a.plot([lo, hi], [lo, hi], color=INK2, lw=0.9, zorder=1)
        a.hlines(A[m], A.qcnn - sd, A.qcnn + sd, color="#c4c4c4", lw=1.1, zorder=1.5)
        a.plot(A.qcnn, A[m], ls="", zorder=3, **MARK[1 if m == "additive" else 2])
        more, less = int((A[m] > A.qcnn + 1e-12).sum()), int((A[m] < A.qcnn - 1e-12).sum())
        tie = len(A) - more - less
        a.annotate(f"{m} model better:\n{more} data sets", (0.03, 0.97), xycoords="axes fraction", ha="left", va="top")
        a.annotate(f"QCNN better:\n{less} data sets" + (f" ({tie} tie)" if tie else ""), (0.97, 0.05), xycoords="axes fraction", ha="right", va="bottom")
        for n, (dx, dy) in tags[m].items():
            a.annotate(SHORT.get(n, n), (A.qcnn[n], A.loc[n, m]), xytext=(dx, dy), textcoords="offset points", ha="center", va="center", color=INK2, fontsize=FS)
        a.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xlabel="test accuracy of the QCNN", xticks=np.arange(0.5, 1.01, 0.1), yticks=np.arange(0.5, 1.01, 0.1))
        a.grid(True)
        a.annotate(s, (0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", fontweight="bold", fontsize=9.5, va="bottom")
        a.annotate(f"{m} model, fitted to labels", (0, 1), xycoords="axes fraction", xytext=(16, 5), textcoords="offset points", fontsize=9.5, va="bottom")
    ax[0].set_ylabel("test accuracy of the low-order model")
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.12, top=0.93)
    save(fig, 5)


if __name__ == "__main__":
    for k in sys.argv[1:] or ("2", "3", "4", "5", "S1"):
        globals()[f"fig{k}"]()
