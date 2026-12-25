import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch


from ucr_data import load_ucr
from fastqcnn import FastQCNN

from qcnnspec.baselines.cnn1d import count_params, make_matched_cnn, make_wide_cnn
from qcnnspec.circuits.qcnn import QCNN, QCNNConfig
from qcnnspec.train.trainer import AffineHead

HERE = Path(__file__).resolve().parent
MISMATCH = {"Chinatown", "GunPointOldVersusYoung", "HouseTwenty"}
LRS = {"qcnn": (0.02, 0.05, 0.1), "cnn": (0.003, 0.01, 0.03), "wide": (0.003, 0.01, 0.03)}
STEPS, BATCH, CAP = 400, 32, 500


def dataset_list():
    rows = list(csv.DictReader(open(HERE / "ucr_binary_table.csv")))
    return [
        r["name"]
        for r in rows
        if int(r["train"]) >= 50
        and int(r["rows_with_nan"]) == 0
        and int(r["test_rows_also_in_train"]) <= 0.05 * int(r["test"])
        and r["name"] not in MISMATCH
    ]


def segment_means(a, n):
    L = a.shape[1]
    c = np.concatenate([np.zeros((len(a), 1)), np.cumsum(a, 1)], 1)
    e = np.linspace(0, L, n + 1)
    i = np.minimum(e.astype(int), L - 1)
    ce = c[:, i] + (e - i) * a[:, i]
    return np.diff(ce, axis=1) * n / L


def load(name, n, cap=CAP):
    raw = load_ucr(name, HERE / "data")
    (xa, ya), (xb, yb) = raw["TRAIN"], raw["TEST"]
    seen = {r.tobytes() for r in xa}
    keep = np.array([r.tobytes() not in seen for r in xb])
    xb, yb = xb[keep], yb[keep]
    if len(ya) > cap:
        rng = np.random.default_rng(0)
        idx = []
        n1 = int(round(cap * ya.mean()))
        for c, m in ((0, cap - n1), (1, n1)):
            idx.append(rng.permutation(np.flatnonzero(ya == c))[:m])
        idx = np.sort(np.concatenate(idx))
        xa, ya = xa[idx], ya[idx]

    def prep(a):
        a = (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-8)
        return segment_means(a, n)

    xa, xb = prep(xa), prep(xb)
    s = np.pi / np.abs(xa).max()
    clipped = float((np.abs(xb * s) > np.pi).mean())
    return xa * s, ya, np.clip(xb * s, -np.pi, np.pi), yb, dict(removed=int((~keep).sum()), clipped=clipped)


def build(kind, n, seed):
    if kind == "qcnn":
        base = QCNN(QCNNConfig(n_qubits=n), seed=seed)
        return AffineHead(FastQCNN(base), scale=3.0), base
    ref = QCNN(QCNNConfig(n_qubits=n), seed=0)
    torch.manual_seed(seed)
    make = make_matched_cnn if kind == "cnn" else make_wide_cnn
    return make(n, len(ref.stages), ref.n_trainable(), input="trig", eta=1.0, pool="none")[0], None


def logits(model, x):
    with torch.no_grad():
        x = torch.as_tensor(x, dtype=torch.float32)
        return torch.cat([model(x[i : i + 256]) for i in range(0, len(x), 256)]).double().numpy()


def train(model, x, y, lr, seed, steps=STEPS):
    x = torch.as_tensor(x, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    g = torch.Generator().manual_seed(int(seed) % (2**31))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    fn = torch.nn.BCEWithLogitsLoss()
    done = 0
    while done < steps:
        p = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), BATCH):
            if done == steps:
                break
            opt.zero_grad()
            loss = fn(model(x[p[i : i + BATCH]]), y[p[i : i + BATCH]])
            loss.backward()
            opt.step()
            done += 1
    return float(loss.detach())


def choose_lr(kind, x, y, n, out):
    path = out / f"lr_{kind}.json"
    if path.exists():
        return json.loads(path.read_text())["lr"]
    rng = np.random.default_rng(12345)
    val = np.concatenate([rng.permutation(np.flatnonzero(y == c))[: max(2, int(round(0.2 * (y == c).sum())))] for c in (0, 1)])
    tr = np.setdiff1d(np.arange(len(y)), val)
    rec = {}
    for lr in LRS[kind]:
        model, _ = build(kind, n, 999)
        train(model, x[tr], y[tr], lr, 999)
        z = logits(model, x[val])
        ll = float(np.mean(np.logaddexp(0, -(2 * y[val] - 1) * z)))
        rec[str(lr)] = dict(acc=float(((z > 0) == (y[val] == 1)).mean()), loss=ll)
    best = max(LRS[kind], key=lambda lr: (rec[str(lr)]["acc"], -rec[str(lr)]["loss"], -lr))
    path.write_text(json.dumps(dict(lr=best, grid=rec, n_val=len(val))))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--sets", default="")
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args()
    torch.set_num_threads(1)
    names = a.sets.split(",") if a.sets else dataset_list()
    code = hashlib.sha256(b"".join((HERE / f).read_bytes() for f in ("run_ucr.py", "fastqcnn.py"))).hexdigest()[:16]
    meta = dict(code=code, torch=torch.__version__, steps=STEPS, batch=BATCH, cap=CAP)
    for j, name in enumerate(names):
        if j % a.shards != a.shard:
            continue
        out = Path(a.out) / f"n{a.n}" / name
        out.mkdir(parents=True, exist_ok=True)
        xa, ya, xb, yb, info = load(name, a.n)
        if not (out / "data.npz").exists():
            np.savez_compressed(out / "data.npz", xa=xa, ya=ya, xb=xb, yb=yb, info=json.dumps(info))
        for kind in ("qcnn", "wide", "cnn"):
            lr = choose_lr(kind, xa, ya, a.n, out)
            for seed in range(a.seeds):
                f = out / f"{kind}_s{seed}.npz"
                if f.exists():
                    continue
                t0 = time.time()
                model, base = build(kind, a.n, seed)
                rec = {}
                if base is not None:
                    rec["params_init"] = base.parameter_vector().astype(float)
                loss = train(model, xa, ya, lr, seed)
                if base is not None:
                    rec["params"] = base.parameter_vector().astype(float)
                    rec["head"] = np.array([float(model.scale.detach()), float(model.bias.detach())])
                za, zb = logits(model, xa), logits(model, xb)
                m = dict(meta, lr=lr, seed=seed, kind=kind, n=a.n, name=name, n_params=count_params(model), last_loss=loss, seconds=time.time() - t0)
                np.savez_compressed(f, za=za, zb=zb, meta=json.dumps(m), **rec)
                if seed == 0:
                    print(name, kind, "lr", lr, "s/run", round(m["seconds"], 1), "train acc", round(float(((za > 0) == (ya == 1)).mean()), 3), flush=True)
    print("shard done", a.shard, flush=True)


if __name__ == "__main__":
    main()
