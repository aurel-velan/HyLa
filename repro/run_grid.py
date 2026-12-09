#!/usr/bin/env python3
"""Reproduction grid for HyLa-SGC node classification (Yu & De Sa, ICLR 2023).

Runs nc/HyLa_repro.py (the authors' nc/HyLa.py plus a best-validation snapshot) for every
(configuration, dataset, seed) and appends one JSON line per run to results.jsonl.
Re-running skips runs that are already in the results file, so the grid can be resumed.

  python repro/run_grid.py                       # main grid: repo + paper configs, seeds 43 and 0-9
  python repro/run_grid.py --tags paper_init1e-5 --seeds 0-9 --datasets cora pubmed
"""
import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "nc" / "HyLa_repro.py"

DATASETS = ["citeseer", "airport", "disease_nc", "pubmed", "cora"]   # slowest first

# Paper, Table 5 (Appendix E.3): d0, d1, K, s, lr1, lr2, epochs
PAPER = {
    "disease_nc": dict(he_dim=16, hyla_dim=100, order=5, lambda_scale=1.0, lr_e=0.05, lr_c=0.0001, epochs=100),
    "airport":    dict(he_dim=16, hyla_dim=1000, order=2, lambda_scale=0.01, lr_e=0.5, lr_c=0.1, epochs=100),
    "pubmed":     dict(he_dim=16, hyla_dim=100, order=5, lambda_scale=0.1, lr_e=0.5, lr_c=0.001, epochs=200),
    "citeseer":   dict(he_dim=16, hyla_dim=500, order=5, lambda_scale=1.0, lr_e=0.1, lr_c=0.001, epochs=100),
    "cora":       dict(he_dim=16, hyla_dim=100, order=2, lambda_scale=1.0, lr_e=0.1, lr_c=0.01, epochs=100),
}


def explicit(hp):
    return [x for k, v in hp.items() for x in (f"-{k}", str(v))]


def config_args(tag, dataset):
    """Command-line arguments for one configuration on one dataset (None = not run)."""
    if tag == "repo":                      # what the README tells you to run: -tuned loads hyper_parameters_16d.json
        return ["-he_dim", "16", "-tuned"]
    if tag == "paper":                     # Table 5 of the paper; Airport is identical to the repo, so not repeated
        return None if dataset == "airport" else explicit(PAPER[dataset])
    if tag == "paper_init1e-5":            # paper config + the paper's stated init U(-1e-5, 1e-5)
        return None if dataset == "airport" else explicit(PAPER[dataset]) + ["-init_scale", "1e-5"]
    if tag == "repo_init1e-5":
        return ["-he_dim", "16", "-tuned", "-init_scale", "1e-5"]
    raise ValueError(f"unknown tag {tag}")


def parse_seeds(spec):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tags", nargs="+", default=["repo", "paper"])
    p.add_argument("--datasets", nargs="+", default=DATASETS)
    p.add_argument("--seeds", default="43,0-9")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=1, help="torch threads per run")
    p.add_argument("--out", default=str(ROOT / "repro" / "results" / "results.jsonl"))
    a = p.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["tag"], r["dataset"], r["seed"]))

    jobs = []
    for seed in parse_seeds(a.seeds):
        for ds in [d for d in DATASETS if d in a.datasets]:
            for tag in a.tags:
                args = config_args(tag, ds)
                if args is None or (tag, ds, seed) in done:
                    continue
                cmd = [sys.executable, "-W", "ignore", str(RUNNER), "-dataset", ds, "-seed", str(seed),
                       "-tag", tag, "-quiet", "-gpu", "-1"] + args
                if ds != "airport":        # README: remove -use_feats for airport (node-level embedding)
                    cmd.append("-use_feats")
                jobs.append((tag, ds, seed, cmd))
    print(f"{len(jobs)} runs to do ({len(done)} already done) -> {out}", flush=True)

    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
    lock = threading.Lock()
    t0 = time.time()
    counter = {"n": 0}

    def run(job):
        tag, ds, seed, cmd = job
        r = subprocess.run(cmd, cwd=ROOT / "nc", env=env, capture_output=True, text=True)
        lines = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
        with lock:
            counter["n"] += 1
            if r.returncode != 0 or not lines:
                with open(out.with_name("errors.log"), "a") as f:
                    f.write(f"{tag} {ds} {seed} rc={r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}\n")
                print(f"[{counter['n']}/{len(jobs)}] FAILED {tag} {ds} seed {seed}", flush=True)
                return
            res = json.loads(lines[-1][len("RESULT "):])
            with open(out, "a") as f:
                f.write(json.dumps(res) + "\n")
            print(f"[{counter['n']}/{len(jobs)}] {tag:>8} {ds:<10} seed {seed:>2}  "
                  f"final {100*res['test_final']:.2f}  es {100*res['test_es']:.2f}  "
                  f"({res['total_time_s']:.0f}s, elapsed {time.time()-t0:.0f}s)", flush=True)

    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(run, jobs))
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
