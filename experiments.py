"""Run the experiments of the paper and write per-seed raw results to results/raw/.

  python experiments.py --suite principal --seeds 10      # Tables 4-11, 13-16, 20-21
  python experiments.py --suite real                      # Table 12 / Fig. 6
  python experiments.py --suite family                    # Tables 22-23 / Fig. 13
  python experiments.py --suite threshold                 # Table 18 / Fig. 9-10
  python experiments.py --suite timing                    # Tables 24-25 / Fig. 14
  python experiments.py --suite aer                       # Table 19 / Fig. 11 (Qiskit Aer)
  python experiments.py --suite all
Then:  python aggregate.py   (tables -> results/tables.md, figures -> results/figures/)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "results", "raw")


def _init():
    import torch
    torch.set_num_threads(1)


def _slim(r, keep_scores=False):
    r = dict(r)
    if not keep_scores:
        r.pop("scores", None); r.pop("labels", None)
    return r


def _save(name, obj):
    os.makedirs(RAW, exist_ok=True)
    with open(os.path.join(RAW, name), "w") as f:
        json.dump(obj, f)


def _done(name):
    return os.path.exists(os.path.join(RAW, name))


# ============================================================================ principal job
def job_principal(ds, seed, parts=("main", "eps", "ablation", "delay", "posterior", "neff")):
    _init()
    from da_avqc.data import make_split, make_stream
    from da_avqc import learners as Lr
    from da_avqc.quantum import noisy_readout_np
    from da_avqc.monitors import probe_divergence

    fname = f"principal_{ds}_s{seed}.json"
    t0 = time.time()
    sp = make_split(ds, seed)
    model = Lr.train_vqc(sp, seed)
    a_q = Lr.vqc_reference(model, sp, seed)
    clf = Lr.train_sgd(sp, seed)
    a_s = Lr.sgd_reference(clf, sp)
    R = {"dataset": ds, "seed": seed, "info": sp.info, "a_star_vqc": a_q, "a_star_sgd": a_s,
         "weights": model.state(), "main": {}, "eps_coupled": {}, "ablation": {}, "delay": {},
         "posterior": {}, "neff": {}, "ks_scope": {}}
    streams = {c: make_stream(sp, c, seed) for c in ["nodrift", "data", "noise", "joint", "posterior"]}
    sgd_trig = {"Static SGD": "static", "SGD + ADWIN": "adwin", "SGD + DDM": "ddm",
                "SGD + Page-Hinkley": "ph", "SGD + KS trigger": "ks", "SGD always-update": "always"}
    if "main" in parts:
        for c in ["nodrift", "data", "noise", "joint"]:
            st = streams[c]
            keep = c == "joint"
            R["main"][c] = {
                "DA-AVQC (dn=0.08)": _slim(Lr.run_vqc(model, sp, st, a_q, seed=seed, delta_n=0.08), keep),
                "DA-AVQC (dn=0.05)": _slim(Lr.run_vqc(model, sp, st, a_q, seed=seed, delta_n=0.05), keep),
                "Static VQC": _slim(Lr.run_vqc(model, sp, st, a_q, seed=seed, mode="static"), keep),
            }
            for name, trig in sgd_trig.items():
                R["main"][c][name] = _slim(Lr.run_sgd(clf, sp, st, a_s, trigger=trig, seed=seed), keep)
    if "eps" in parts:
        for e in [0.01, 0.02, 0.03, 0.05, 0.08, 0.10]:
            R["eps_coupled"][str(e)] = _slim(Lr.run_vqc(model, sp, streams["data"], a_q, seed=seed, eps=e, eps_stop=e))
    if "ablation" in parts:
        for name, (strat, m) in {"FI-Select m=2": ("fi", 2), "Fixed last m=2": ("fixed_last", 2),
                                 "Fixed first m=2": ("fixed_first", 2), "Random m=2": ("random", 2),
                                 "Batch-mean gradient-norm m=2": ("gradnorm", 2), "FI-Select m=1": ("fi", 1),
                                 "Fixed last m=1": ("fixed_last", 1), "Full (3 layers)": ("full", 3),
                                 "Cold start (3 layers, re-initialised)": ("cold", 3)}.items():
            R["ablation"][name] = _slim(Lr.run_vqc(model, sp, streams["data"], a_q, seed=seed, strategy=strat, m=m))
    if "delay" in parts:
        for d in [1, 2, 3, 4]:
            R["delay"][str(d)] = {
                "DA-AVQC": _slim(Lr.run_vqc(model, sp, streams["data"], a_q, seed=seed, delay=d)),
                "SGD + ADWIN": _slim(Lr.run_sgd(clf, sp, streams["data"], a_s, trigger="adwin", seed=seed, delay=d)),
                "SGD + KS": _slim(Lr.run_sgd(clf, sp, streams["data"], a_s, trigger="ks", seed=seed, delay=d)),
            }
    if "posterior" in parts:
        st = streams["posterior"]
        P = {"Static VQC": Lr.run_vqc(model, sp, st, a_q, seed=seed, mode="static"),
             "DA-AVQC (KS only)": Lr.run_vqc(model, sp, st, a_q, seed=seed)}
        for d in [0, 1, 2]:
            P[f"DA-AVQC + ADWIN error monitor, d={d}"] = Lr.run_vqc(model, sp, st, a_q, seed=seed, delay=d,
                                                                    error_monitor=True)
        P["Static SGD"] = Lr.run_sgd(clf, sp, st, a_s, trigger="static", seed=seed)
        P["SGD + ADWIN"] = Lr.run_sgd(clf, sp, st, a_s, trigger="adwin", seed=seed)
        R["posterior"] = {k: _slim(v) for k, v in P.items()}
        # Table 13: KS scope (pool reference, one batch each)
        from da_avqc.monitors import max_ks
        R["ks_scope"] = {
            "stationary": max_ks(sp.pool_X, streams["nodrift"].batches[4].X),
            "covariate": max_ks(sp.pool_X, streams["data"].batches[4].X),
            "posterior": max_ks(sp.pool_X, streams["posterior"].batches[4].X),
            "acc_pre": float(np.mean(P["Static VQC"]["acc"][:4])),
            "acc_post": P["Static VQC"]["acc"][4],
        }
        if "main" in parts:
            R["ks_scope"]["acc_cov"] = R["main"]["data"]["Static VQC"]["acc"][4]
    if "neff" in parts:
        a9 = Lr.vqc_reference(model, sp, seed, n_exp=9.0)
        rng = np.random.default_rng(777 + seed)
        zr = model.z(sp.probe_X)
        divs = [probe_divergence(noisy_readout_np(zr, 0.01, rng, 0.5, 9.0), zr) for _ in range(100)]
        q99 = float(np.quantile(divs, 0.99))
        N = {"a_star_9": a9, "base_div_9": float(np.mean(divs)), "q99_9": q99}
        for c in ["nodrift", "noise", "joint"]:
            st = streams[c]
            N[c] = {"DA-AVQC (dn=0.08)": _slim(Lr.run_vqc(model, sp, st, a9, seed=seed, n_exp=9.0)),
                    "DA-AVQC (per-profile q99)": _slim(Lr.run_vqc(model, sp, st, a9, seed=seed, n_exp=9.0, delta_n=q99)),
                    "Static VQC": _slim(Lr.run_vqc(model, sp, st, a9, seed=seed, n_exp=9.0, mode="static"))}
        R["neff"] = N
    R["runtime_s"] = time.time() - t0
    _save(fname, R)
    return fname, R["runtime_s"]


# ============================================================================ real-data streams
def job_real(kind, seed):
    _init()
    from da_avqc.data import kddtest_stream, ciciot_stream
    from da_avqc import learners as Lr
    sp, st = (kddtest_stream if kind == "kddtest" else ciciot_stream)(seed)
    model = Lr.train_vqc(sp, seed)
    cfg = dict(Lr.CFG, p_base=0.0)  # Table 12: no simulated read-out noise
    a_q = Lr.vqc_reference(model, sp, seed, cfg=cfg)
    clf = Lr.train_sgd(sp, seed); a_s = Lr.sgd_reference(clf, sp)
    R = {"kind": kind, "seed": seed,
         "DA-AVQC": _slim(Lr.run_vqc(model, sp, st, a_q, seed=seed, cfg=cfg)),
         "Static VQC": _slim(Lr.run_vqc(model, sp, st, a_q, seed=seed, mode="static", cfg=cfg)),
         "Static SGD": _slim(Lr.run_sgd(clf, sp, st, a_s, trigger="static", seed=seed)),
         "SGD + ADWIN": _slim(Lr.run_sgd(clf, sp, st, a_s, trigger="adwin", seed=seed))}
    _save(f"real_{kind}_s{seed}.json", R)
    return kind, seed


# ============================================================================ emerging families
def job_family(ds, seed):
    _init()
    from da_avqc.data import family_split
    from da_avqc import learners as Lr
    out = {"dataset": ds, "seed": seed}
    model = clf = None
    for prev in [0.5, 0.05, 0.01]:
        sp, st = family_split(ds, seed, prev)
        if model is None:  # identical pool for every prevalence (same rng draws)
            model = Lr.train_vqc(sp, seed)
            clf = Lr.train_sgd(sp, seed)
        a_q = Lr.vqc_reference(model, sp, seed, prevalence=prev)
        a_s = Lr.sgd_reference(clf, sp, prevalence=prev)
        res = {"DA-AVQC": Lr.run_vqc(model, sp, st, a_q, seed=seed),
               "Static VQC": Lr.run_vqc(model, sp, st, a_q, seed=seed, mode="static")}
        for n, t in {"Static SGD": "static", "SGD + ADWIN": "adwin", "SGD + KS trigger": "ks",
                     "SGD always-update": "always"}.items():
            res[n] = Lr.run_sgd(clf, sp, st, a_s, trigger=t, seed=seed)
        from da_avqc.metrics import operating
        for k, r in res.items():
            r["op"] = operating(r["labels"], r["scores"])
            r["pre_acc"] = float(np.mean(r["acc"][:st.onset]))
        out[str(prev)] = {k: _slim(v) for k, v in res.items()}
    _save(f"family_{ds}_s{seed}.json", out)
    return ds, seed


# ============================================================================ threshold transfer
def job_threshold():
    _init()
    from sklearn.metrics import roc_auc_score
    from da_avqc.data import make_split, Preprocessor
    from da_avqc import learners as Lr
    from da_avqc.quantum import VQC, noisy_readout_np
    from da_avqc.monitors import probe_divergence

    def wilson(k, n, z=1.96):
        p = k / n
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return p, max(0.0, c - h), min(1.0, c + h)

    models = {}

    def get_model(ds, seed, n=6, L=3):
        key = (ds, seed, n, L)
        if key not in models:
            sp = make_split(ds, seed)
            if n != 6:  # re-fit preprocessing with n principal components
                from da_avqc.data import load_raw
                X, y, _ = load_raw(ds)
                rng = np.random.default_rng(seed)
                idx = rng.permutation(len(y))[:1440]
                pool = idx[:1200]
                prep = Preprocessor(n).fit(X[pool])
                sp.pool_X, sp.pool_y = prep.transform(X[pool]), y[pool]
            m = VQC(n, L, seed=seed)
            m.fit(sp.pool_X, sp.pool_y, epochs=45, lr=0.08, batch=32, p=0.01, seed=seed)
            models[key] = (m, sp)
        return models[key]

    profiles = [("base (NSL-KDD s0, n6L3, p0=0.01, g=0.5, analytic)", {}),
                ("p_base=0.005", {"p0": 0.005}), ("p_base=0.02", {"p0": 0.02}),
                ("gamma=0.25", {"g": 0.25}), ("gamma=1.0", {"g": 1.0}),
                ("shots=4096", {"shots": 4096}), ("shots=1024", {"shots": 1024}), ("shots=256", {"shots": 256}),
                ("probe set B", {"probe": 1}), ("probe set C", {"probe": 2}),
                ("model seed 1", {"seed": 1}), ("model seed 2", {"seed": 2}),
                ("UNSW-NB15 model", {"ds": "UNSW-NB15"}), ("ToN-IoT model", {"ds": "ToN-IoT"}),
                ("circuit n4 L2", {"n": 4, "L": 2}), ("circuit n8 L3", {"n": 8, "L": 3}),
                ("stress: p0=0.02, g=1.0, 1024 shots", {"p0": 0.02, "g": 1.0, "shots": 1024})]
    rows = []
    for name, pr in profiles:
        m, sp = get_model(pr.get("ds", "NSL-KDD"), pr.get("seed", 0), pr.get("n", 6), pr.get("L", 3))
        pb = pr.get("probe", 0)
        probe = sp.pool_X[40 * pb:40 * (pb + 1)]
        p0, g, shots = pr.get("p0", 0.01), pr.get("g", 0.5), pr.get("shots")
        rng = np.random.default_rng(2024)
        zr = m.z(probe)
        div = lambda p: probe_divergence(noisy_readout_np(zr, p, rng, g, 6.0, shots), zr)  # noqa: E731
        cal = np.array([div(p0) for _ in range(100)])
        base = np.array([div(p0) for _ in range(200)])
        drift = np.array([div(p) for p in (0.05, 0.08, 0.12) for _ in range(200)])
        q99 = float(np.quantile(cal, 0.99)); m3 = float(cal.mean() + 3 * cal.std())
        y = np.r_[np.zeros(len(base)), np.ones(len(drift))]; s = np.r_[base, drift]
        aucs = []
        brng = np.random.default_rng(1)
        for _ in range(1000):
            ii = brng.integers(0, len(y), len(y))
            if 0 < y[ii].sum() < len(ii):
                aucs.append(roc_auc_score(y[ii], s[ii]))
        rows.append({"profile": name, "base_mean": float(cal.mean()), "base_sd": float(cal.std()),
                     "fixed_fpr": wilson(int((base > 0.08).sum()), len(base)),
                     "fixed_fnr": float(np.mean(drift <= 0.08)),
                     "fixed005_fpr": float(np.mean(base > 0.05)),
                     "q99": q99, "q99_fpr": wilson(int((base > q99).sum()), len(base)),
                     "q99_fnr": float(np.mean(drift <= q99)),
                     "m3": m3, "m3_fpr": float(np.mean(base > m3)),
                     "auc": float(roc_auc_score(y, s)), "auc_lo": float(np.quantile(aucs, 0.025)),
                     "auc_hi": float(np.quantile(aucs, 0.975)),
                     "mild_miss_m3": float(np.mean(np.array([div(0.03) for _ in range(200)]) <= m3))})
    # Fig. 10: FPR / FNR versus delta_n on the base profile
    m, sp = get_model("NSL-KDD", 0)
    zr = m.z(sp.pool_X[:40]); rng = np.random.default_rng(7)
    base = np.array([probe_divergence(noisy_readout_np(zr, 0.01, rng), zr) for _ in range(200)])
    drift = np.array([probe_divergence(noisy_readout_np(zr, p, rng), zr) for p in (0.05, 0.08, 0.12) for _ in range(200)])
    sweep = [{"dn": float(d), "fpr": float(np.mean(base > d)), "fnr": float(np.mean(drift <= d))}
             for d in np.linspace(0.02, 0.15, 14)]
    _save("threshold.json", {"rows": rows, "sweep": sweep})
    return "threshold", len(rows)


# ============================================================================ timing
def job_timing():
    _init()
    from da_avqc.data import make_split, make_stream
    from da_avqc import learners as Lr
    from da_avqc.monitors import max_ks
    sp = make_split("NSL-KDD", 0)
    m = Lr.train_vqc(sp, 0); clf = Lr.train_sgd(sp, 0)
    b = make_stream(sp, "data", 0).batches[5]
    Xa, ya = b.X[:60], b.y[:60]
    rng = np.random.default_rng(0)
    import copy
    rows = {
        "SGD inference, 120 flows": Lr.timeit(lambda: clf.predict_proba(b.X)),
        "KS data monitor, 120 flows": Lr.timeit(lambda: max_ks(sp.pool_X, b.X)),
        "SGD adaptation cycle (60 samples, 12 epochs)": Lr.timeit(lambda: Lr._sgd_fit(copy.deepcopy(clf), Xa, ya, 12, rng)),
        "VQC inference, 120 flows": Lr.timeit(lambda: m.predict_proba(b.X, 0.01, rng)),
        "VQC device probe, 40 inputs": Lr.timeit(lambda: m.predict_proba(sp.probe_X, 0.01, rng)),
        "VQC FI-Select partial adaptation cycle (60 samples, 12 epochs)": Lr.timeit(
            lambda: (lambda mm: (mm.fit(Xa, ya, epochs=12, lr=0.08, batch=20, p=0.01,
                                        layers=np.argsort(-mm.fisher_trace(Xa, ya, p=0.01))[:2].tolist())))(m.clone()), 3),
    }
    _save("timing.json", {"rows": rows, "evals": {"SGD inference, 120 flows": 0, "KS data monitor, 120 flows": 0,
                                                    "SGD adaptation cycle (60 samples, 12 epochs)": 0,
                                                    "VQC inference, 120 flows": 120, "VQC device probe, 40 inputs": 40,
                                                    "VQC FI-Select partial adaptation cycle (60 samples, 12 epochs)": 58380}})
    return "timing", 1


def job_aer():
    import aer_check
    rows = aer_check.run()
    _save("aer.json", {"rows": rows})
    return "aer", len(rows)


# ============================================================================ driver
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="principal",
                    choices=["principal", "real", "family", "threshold", "timing", "aer", "all"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--datasets", nargs="*", default=["NSL-KDD", "UNSW-NB15", "ToN-IoT"])
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    suites = ["principal", "real", "family", "threshold", "timing", "aer"] if a.suite == "all" else [a.suite]
    jobs = []
    for s in suites:
        if s == "principal":
            jobs += [(job_principal, (d, k), f"principal_{d}_s{k}.json") for d in a.datasets for k in range(a.seeds)]
        elif s == "real":
            jobs += [(job_real, (kind, k), f"real_{kind}_s{k}.json") for kind in ["kddtest", "ciciot"]
                     for k in range(min(5, a.seeds))]
        elif s == "family":
            jobs += [(job_family, (d, k), f"family_{d}_s{k}.json") for d in a.datasets for k in range(a.seeds)]
        elif s == "threshold":
            jobs.append((job_threshold, (), "threshold.json"))
        elif s == "timing":
            jobs.append((job_timing, (), "timing.json"))
        elif s == "aer":
            jobs.append((job_aer, (), "aer.json"))
    todo = [j for j in jobs if a.force or not _done(j[2])]
    print(f"{len(todo)} of {len(jobs)} jobs to run with {a.workers} workers", flush=True)
    timing = [j for j in todo if j[0] is job_timing]  # timing must run alone (single core)
    rest = [j for j in todo if j[0] is not job_timing]
    t0 = time.time()
    # one job per worker process: frees the cached datasets (ToN-IoT is large) after every job
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as ex:
        futs = {ex.submit(f, *args): name for f, args, name in rest}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                fu.result()
                print(f"[{i}/{len(rest)}] done {futs[fu]}  ({time.time() - t0:.0f}s)", flush=True)
            except Exception:
                print(f"[{i}/{len(rest)}] FAILED {futs[fu]}\n{traceback.format_exc()}", flush=True)
    for f, args, name in timing:
        f(*args)
        print(f"done {name}", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    sys.exit(main())
