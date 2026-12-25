import argparse
import json
import time
from pathlib import Path

import numpy as np
import run_ucr as r
import torch
from torch import nn


class TrigMLP(nn.Module):
    def __init__(self, n, hidden):
        super().__init__()
        self.a = nn.Linear(2 * n, hidden)
        self.b = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.b(torch.tanh(self.a(torch.cat([torch.cos(x), torch.sin(x)], 1)))).squeeze(-1)


def hidden_for(n, target):
    return max(1, round((target - 1) / (2 * n + 2)))


def build(kind, n, seed):
    if kind != "mlp":
        return ORIG(kind, n, seed)
    target = r.QCNN(r.QCNNConfig(n_qubits=n), seed=0).n_trainable()
    torch.manual_seed(seed)
    return TrigMLP(n, hidden_for(n, target)), None


ORIG = r.build
r.build = build
r.LRS["mlp"] = (0.003, 0.01, 0.03)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=str(r.HERE / "results"))
    a = ap.parse_args()
    torch.set_num_threads(1)
    for name in r.dataset_list():
        out = Path(a.out) / f"n{a.n}" / name
        out.mkdir(parents=True, exist_ok=True)
        xa, ya, xb, yb, info = r.load(name, a.n)
        if not (out / "data.npz").exists():
            np.savez_compressed(out / "data.npz", xa=xa, ya=ya, xb=xb, yb=yb, info=json.dumps(info))
        lr = r.choose_lr("mlp", xa, ya, a.n, out)
        for seed in range(a.seeds):
            f = out / f"mlp_s{seed}.npz"
            if f.exists():
                continue
            t0 = time.time()
            model, _ = build("mlp", a.n, seed)
            loss = r.train(model, xa, ya, lr, seed)
            m = dict(lr=lr, seed=seed, kind="mlp", n=a.n, name=name, n_params=r.count_params(model), last_loss=loss, seconds=time.time() - t0)
            np.savez_compressed(f, za=r.logits(model, xa), zb=r.logits(model, xb), meta=json.dumps(m))
        print(name, "lr", lr, flush=True)


if __name__ == "__main__":
    main()
