import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIRST = ["n12", "quarter", "half", "rank", "long", "n16"]
TUNED = ["tuned_quarter", "tuned_half", "tuned_n12", "tuned_rank"]


def run(*args):
    print("python", *args, flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    subprocess.run([sys.executable, *args], cwd=HERE, env=env, check=True)


def train():
    run("run_ucr.py")
    run("run_mlp.py")
    for tag in FIRST[1:]:
        run("run_variants.py", "--variant", tag)
    run("run_tuned.py")


def analyze():
    for tag in FIRST + TUNED:
        run("analyze_ucr.py", "--dir", f"results/{tag}")
        run("stats.py", tag)
    run("spectrum.py")
    run("spectrum.py", "--merge")
    for shard in ("0", "1"):
        run("mechanism.py", "--shard", shard, "--shards", "2")
    run("order_shares.py")
    run("unlabeled.py", "n12", "rank")
    for tag in TUNED:
        run("order_shares.py", "--dirs", tag, "--out", f"tuned_order_shares_{tag[6:]}.csv")
        run("unlabeled.py", f"unlabeled_{tag}.csv", tag)
    run("rocket.py")


def paper():
    run("check_theorem.py")
    run("make_numbers.py")
    run("make_figs.py")
    run("make_numbers_appendix.py")


if __name__ == "__main__":
    for step in sys.argv[1:] or ("train", "analyze", "paper"):
        {"train": train, "analyze": analyze, "paper": paper}[step]()
