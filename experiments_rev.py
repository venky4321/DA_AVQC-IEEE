"""Additional experiments requested in the review (results -> results/raw/rev_*.json).

  imbalance : emerging-family streams at 5% / 1% prevalence with validation-calibrated thresholds,
              threshold re-calibration after adaptation and cost-sensitive (class-weighted) adaptation
  disjoint  : principal comparison on pairwise-disjoint 20,000-record subsamples (no shared records)
  long      : 36-batch streams (data drift at batch 4, hardware-noise drift at batch 20)

  python experiments_rev.py --suite all --workers 6
Sustained / per-event recovery and class-sensitive metrics of the principal streams are computed
from the existing principal results by aggregate_rev.py (no rerun needed).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "results", "raw")
DS = ["NSL-KDD", "UNSW-NB15", "ToN-IoT"]
N_DISJOINT = {"NSL-KDD": 6, "UNSW-NB15": 8, "ToN-IoT": 10}


def _init():
    import torch
    torch.set_num_threads(1)


def _slim(r, keep=False):
    r = dict(r)
    if not keep:
        r.pop("scores", None); r.pop("labels", None)
    return r


def _save(name, obj):
    os.makedirs(RAW, exist_ok=True)
    with open(os.path.join(RAW, name), "w") as f:
        json.dump(obj, f)


def job_imbalance(ds, seed):
    _init()
    from da_avqc.data import family_split
    from da_avqc import learners as Lr
    from da_avqc.metrics import operating
    out = {"dataset": ds, "seed": seed}
    model = None
    for prev in [0.05, 0.01]:
        sp, st = family_split(ds, seed, prev)
        if model is None:
            model = Lr.train_vqc(sp, seed)
        a_q = Lr.vqc_reference(model, sp, seed, prevalence=prev)
        w = (1 - prev) / prev
        variants = {
            "DA-AVQC, threshold 0.5 (as Table 23)": dict(),
            "DA-AVQC, validation-calibrated threshold": dict(thr_mode="val"),
            "DA-AVQC, threshold re-calibrated after adaptation": dict(thr_mode="recal"),
            "DA-AVQC, cost-sensitive adaptation": dict(pos_weight=w),
            "DA-AVQC, cost-sensitive + re-calibrated threshold": dict(pos_weight=w, thr_mode="recal"),
            "Static VQC, validation-calibrated threshold": dict(mode="static", thr_mode="val"),
        }
        res = {}
        for name, kw in variants.items():
            r = Lr.run_vqc(model, sp, st, a_q, seed=seed, **kw)
            op = operating(r["labels"], r["scores"])
            y = np.asarray(r["labels"]); s = np.asarray(r["scores"]) >= 0.5
            op["bal_acc"] = float(0.5 * (np.mean(s[y == 1]) + np.mean(~s[y == 0])))
            op["n_alerts"] = int(s.sum())
            r["op"] = op
            res[name] = _slim(r)
        out[str(prev)] = res
    _save(f"rev_imbalance_{ds}_s{seed}.json", out)
    return ds, seed


def job_disjoint(ds, seed):
    _init()
    from da_avqc.data import make_split, make_stream
    from da_avqc import learners as Lr
    sp = make_split(ds, seed, disjoint=True)
    model = Lr.train_vqc(sp, seed)
    a_q = Lr.vqc_reference(model, sp, seed)
    clf = Lr.train_sgd(sp, seed); a_s = Lr.sgd_reference(clf, sp)
    out = {"dataset": ds, "seed": seed, "a_star": a_q}
    for c in ["data", "joint"]:
        st = make_stream(sp, c, seed)
        out[c] = {"DA-AVQC": _slim(Lr.run_vqc(model, sp, st, a_q, seed=seed)),
                  "Static VQC": _slim(Lr.run_vqc(model, sp, st, a_q, seed=seed, mode="static")),
                  "SGD + ADWIN": _slim(Lr.run_sgd(clf, sp, st, a_s, trigger="adwin", seed=seed)),
                  "SGD + KS trigger": _slim(Lr.run_sgd(clf, sp, st, a_s, trigger="ks", seed=seed))}
    _save(f"rev_disjoint_{ds}_s{seed}.json", out)
    return ds, seed


def job_long(ds, seed):
    _init()
    from da_avqc.data import make_split, make_stream
    from da_avqc import learners as Lr
    sp = make_split(ds, seed)
    model = Lr.train_vqc(sp, seed)
    a_q = Lr.vqc_reference(model, sp, seed)
    clf = Lr.train_sgd(sp, seed); a_s = Lr.sgd_reference(clf, sp)
    out = {"dataset": ds, "seed": seed, "a_star": a_q}
    for c in ["nodrift", "data", "joint"]:
        st = make_stream(sp, c, seed, n_batches=36, t_data=4, t_noise=20)
        out[c] = {"DA-AVQC": _slim(Lr.run_vqc(model, sp, st, a_q, seed=seed)),
                  "Static VQC": _slim(Lr.run_vqc(model, sp, st, a_q, seed=seed, mode="static")),
                  "SGD + ADWIN": _slim(Lr.run_sgd(clf, sp, st, a_s, trigger="adwin", seed=seed)),
                  "SGD + KS trigger": _slim(Lr.run_sgd(clf, sp, st, a_s, trigger="ks", seed=seed))}
    _save(f"rev_long_{ds}_s{seed}.json", out)
    return ds, seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", choices=["imbalance", "disjoint", "long", "all"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    suites = ["imbalance", "disjoint", "long"] if a.suite == "all" else [a.suite]
    jobs = []
    for s in suites:
        if s == "imbalance":
            jobs += [(job_imbalance, (d, k), f"rev_imbalance_{d}_s{k}.json") for d in DS for k in range(10)]
        if s == "disjoint":
            jobs += [(job_disjoint, (d, k), f"rev_disjoint_{d}_s{k}.json") for d in DS for k in range(N_DISJOINT[d])]
        if s == "long":
            jobs += [(job_long, (d, k), f"rev_long_{d}_s{k}.json") for d in DS for k in range(10)]
    todo = [j for j in jobs if not os.path.exists(os.path.join(RAW, j[2]))]
    print(f"{len(todo)} of {len(jobs)} jobs to run", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        futs = {ex.submit(f, *args): n for f, args, n in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                fu.result(); print(f"[{i}/{len(todo)}] done {futs[fu]} ({time.time() - t0:.0f}s)", flush=True)
            except Exception:
                print(f"[{i}/{len(todo)}] FAILED {futs[fu]}\n{traceback.format_exc()}", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
