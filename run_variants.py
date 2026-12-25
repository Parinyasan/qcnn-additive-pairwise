import argparse
import hashlib
import json
import shutil
import time

import numpy as np
import run_mlp
import run_ucr as r
import torch


def rank_uniform(xa, xb):
    out = []
    for x in (xa, xb):
        z = np.empty_like(x)
        for j in range(x.shape[1]):
            s = np.sort(xa[:, j])
            u = 0.5 * (np.searchsorted(s, x[:, j], "left") + np.searchsorted(s, x[:, j], "right"))
            z[:, j] = (u + 0.5) / (len(s) + 1)
        out.append(2 * np.pi * z - np.pi)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["n16", "long", "rank", "quarter", "half"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(1)
    n = 16 if a.variant == "n16" else 12
    steps = 1600 if a.variant == "long" else r.STEPS
    code = hashlib.sha256(b"".join((r.HERE / f).read_bytes() for f in ("run_ucr.py", "run_mlp.py", "run_variants.py", "fastqcnn.py"))).hexdigest()[:16]
    for j, name in enumerate(r.dataset_list()):
        if j % a.shards != a.shard:
            continue
        out = r.HERE / "results" / a.variant / name
        out.mkdir(parents=True, exist_ok=True)
        xa, ya, xb, yb, info = r.load(name, n)
        if a.variant == "rank":
            xa, xb = rank_uniform(xa, xb)
        if a.variant in ("quarter", "half"):
            c = 0.25 if a.variant == "quarter" else 0.5
            xa, xb = c * xa, c * xb
        if not (out / "data.npz").exists():
            np.savez_compressed(out / "data.npz", xa=xa, ya=ya, xb=xb, yb=yb, info=json.dumps(info))
        for kind in ("qcnn", "wide", "mlp"):
            src = r.HERE / "results/n12" / name / f"lr_{kind}.json"
            shutil.copy(src, out / src.name)
            lr = json.loads(src.read_text())["lr"]
            for seed in range(a.seeds):
                f = out / f"{kind}_s{seed}.npz"
                if f.exists():
                    continue
                t0 = time.time()
                model, base = r.build(kind, n, seed)
                rec = {}
                if base is not None:
                    rec["params_init"] = base.parameter_vector().astype(float)
                loss = r.train(model, xa, ya, lr, seed, steps)
                if base is not None:
                    rec["params"] = base.parameter_vector().astype(float)
                    rec["head"] = np.array([float(model.scale.detach()), float(model.bias.detach())])
                m = dict(lr=lr, seed=seed, kind=kind, n=n, name=name, steps=steps, variant=a.variant, code=code, n_params=r.count_params(model), last_loss=loss, seconds=time.time() - t0)
                np.savez_compressed(f, za=r.logits(model, xa), zb=r.logits(model, xb), meta=json.dumps(m), **rec)
        print(a.variant, name, flush=True)
    print("done", a.variant, a.shard, flush=True)


if __name__ == "__main__":
    main()
