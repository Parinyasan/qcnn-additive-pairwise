import argparse
import hashlib
import json
import os
import time

import numpy as np
import run_mlp
import run_ucr as r
import torch

GRID = {"qcnn": (0.02, 0.05, 0.1, 0.2), "mlp": (0.003, 0.01, 0.03, 0.1), "wide": (0.003, 0.01, 0.03, 0.1)}
STEPS, SEEDS, N = 1600, 3, 12
RANGES = ("quarter", "half", "n12", "rank")


def save(path, **kw):
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **kw)
    os.replace(tmp, path)


def tune(kind, lr, x, y):
    rng = np.random.default_rng(12345)
    val = np.concatenate([rng.permutation(np.flatnonzero(y == c))[: max(2, int(round(0.2 * (y == c).sum())))] for c in (0, 1)])
    tr = np.setdiff1d(np.arange(len(y)), val)
    model, _ = r.build(kind, N, 999)
    r.train(model, x[tr], y[tr], lr, 999, STEPS)
    z = r.logits(model, x[val])
    return dict(acc=float(((z > 0) == (y[val] == 1)).mean()), loss=float(np.mean(np.logaddexp(0, -(2 * y[val] - 1) * z))))


def job(tag, name, kind, code):
    src = r.HERE / "results" / tag / name / "data.npz"
    out = r.HERE / "results" / f"tuned_{tag}" / name
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(src)
    if not (out / "data.npz").exists():
        save(out / "data.npz", **{k: d[k] for k in d.files})
    x, y = d["xa"], d["ya"]
    path = out / f"lr_{kind}.json"
    rec = json.loads(path.read_text())["grid"] if path.exists() else {}
    for lr in GRID[kind]:
        if str(lr) not in rec:
            rec[str(lr)] = tune(kind, lr, x, y)
            path.write_text(json.dumps(dict(lr=None, grid=rec)))
    best = max(GRID[kind], key=lambda lr: (rec[str(lr)]["acc"], -rec[str(lr)]["loss"], -lr))
    path.write_text(json.dumps(dict(lr=best, grid=rec)))
    for seed in range(SEEDS):
        f = out / f"{kind}_s{seed}.npz"
        if f.exists():
            continue
        t0 = time.time()
        model, base = r.build(kind, N, seed)
        p = {}
        if base is not None:
            p["params_init"] = base.parameter_vector().astype(float)
        loss = r.train(model, x, y, best, seed, STEPS)
        if base is not None:
            p["params"] = base.parameter_vector().astype(float)
            p["head"] = np.array([float(model.scale.detach()), float(model.bias.detach())])
        m = dict(lr=best, seed=seed, kind=kind, n=N, name=name, steps=STEPS, variant=f"tuned_{tag}", code=code, n_params=r.count_params(model), last_loss=loss, seconds=time.time() - t0)
        save(f, za=r.logits(model, x), zb=r.logits(model, d["xb"]), meta=json.dumps(m), **p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(1)
    code = hashlib.sha256(b"".join((r.HERE / f).read_bytes() for f in ("run_ucr.py", "run_mlp.py", "run_tuned.py", "fastqcnn.py"))).hexdigest()[:16]
    jobs = [(t, n, k) for k in ("qcnn", "mlp", "wide") for t in RANGES for n in r.dataset_list()]
    for t, n, k in jobs[a.shard :: a.shards]:
        t0 = time.time()
        job(t, n, k, code)
        print(t, n, k, round(time.time() - t0), "s", flush=True)
    print("worker done", a.shard, flush=True)


if __name__ == "__main__":
    main()
