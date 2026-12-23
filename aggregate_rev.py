"""Aggregate the review analyses into results/rev_tables.json (+ .md) and results/figures/rev_*.png.

R1: sustained and per-event recovery under joint drift + class-sensitive metrics (from principal_*.json)
R2: validation-calibrated thresholds / cost-sensitive adaptation at 5% and 1% prevalence (rev_imbalance_*)
R3: disjoint-subsample check of the principal comparison (rev_disjoint_*)
R4: 36-batch streams (rev_long_*)
R5: cross-check of the Table-23 column definitions on our own emerging-family results (family_*)
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import numpy as np

from da_avqc.metrics import mean_ci, paired

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "results", "raw")
FIG = os.path.join(ROOT, "results", "figures")
DS = ["NSL-KDD", "UNSW-NB15", "ToN-IoT"]
EPS = 0.05


def load(prefix):
    out = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(RAW, prefix + "*.json"))):
        r = json.load(open(f))
        out[r["dataset"]].append(r)
    return out


def ci(x, nd=3):
    m, lo, hi = mean_ci(x)
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


# ----------------------------------------------------------------------------- recovery definitions
def first_passage(a, k, end, ref, eps=EPS):
    for i in range(k, end):
        if a[i] >= ref - eps:
            return i - k
    return None


def sustained(a, k, end, ref, w=2, eps=EPS):
    """first i >= k such that batches i .. i+w-1 (truncated at the window end) are all within eps"""
    for i in range(k, end):
        j = min(end, i + w)
        if all(a[t] >= ref - eps for t in range(i, j)) and (j - i == w or j == end):
            return i - k
    return None


def stable(a, k, end, ref, eps=EPS):
    """first i >= k from which every remaining batch of the window stays within eps"""
    for i in range(k, end):
        if all(a[t] >= ref - eps for t in range(i, end)):
            return i - k
    return None


def summarise(Rs, H):
    rec = [r is not None for r in Rs]
    return f"{sum(rec)}/{len(Rs)}; {np.mean([H if r is None else r for r in Rs]):.2f}"


def relapse(a, k, end, ref, eps=EPS):
    r = first_passage(a, k, end, ref, eps)
    if r is None:
        return False
    return any(a[t] < ref - eps for t in range(k + r, end))


# ============================================================================ R1
def r1(P):
    rows, rows_c = [], []
    for d in DS:
        if d not in P:
            continue
        for m in ["DA-AVQC (dn=0.08)", "Static VQC", "SGD + ADWIN", "SGD + KS trigger"]:
            runs = [r["main"]["joint"][m] for r in P[d]]
            cells = []
            for k, end in [(4, 12), (4, 8), (8, 12)]:
                H = end - k
                cells.append(summarise([first_passage(x["acc"], k, end, x["a_star"]) for x in runs], H))
                cells.append(summarise([sustained(x["acc"], k, end, x["a_star"]) for x in runs], H))
                cells.append(summarise([stable(x["acc"], k, end, x["a_star"]) for x in runs], H))
            rl = sum(relapse(x["acc"], 4, 12, x["a_star"]) for x in runs)
            rows.append([d, m] + cells + [f"{rl}/{len(runs)}"])
        for c, lab in [("data", "data only"), ("noise", "noise only"), ("joint", "joint")]:
            for m in ["DA-AVQC (dn=0.08)", "Static VQC", "SGD + ADWIN", "SGD + KS trigger"]:
                runs = [r["main"][c][m] for r in P[d]]
                rows_c.append([d, lab, m, ci([x["acc_post"] for x in runs]),
                               ci([x["post"]["rec"] for x in runs]),
                               ci([1 - 0.5 * (x["post"]["fpr"] + x["post"]["fnr"]) for x in runs]),
                               ci([x["post"]["auprc"] for x in runs])])
    return rows, rows_c


# ============================================================================ R2
def r2(I):
    rows = []
    for d in DS:
        if d not in I:
            continue
        for prev in ["0.05", "0.01"]:
            for m in I[d][0][prev]:
                ops = [r[prev][m]["op"] for r in I[d]]
                runs = [r[prev][m] for r in I[d]]
                prec = [o["precision"] for o in ops if not np.isnan(o["precision"])]
                pc = "undefined (0/%d)" % len(ops) if not prec else f"{np.mean(prec):.2f} ({len(prec)}/{len(ops)})"
                rec_bal = summarise([sustained(x["bal"], 4, 12, bal_ref(x)) for x in runs], 8)
                rows.append([d, f"{float(prev) * 100:g}%", m, ci([o["recall"] for o in ops], 2),
                             f"{np.mean([o['fpr'] for o in ops]):.3f}", pc,
                             ci([o["bal_acc"] for o in ops], 3), ci([o["ap"] for o in ops], 2),
                             f"{np.mean([o['alerts'] for o in ops]):.0f}", rec_bal])
    return rows


def bal_ref(x):
    """pre-onset mean balanced accuracy of the same run (reference for balanced-accuracy recovery)"""
    return float(np.mean(x["bal"][:4]))


# ============================================================================ R3
def r3(D, P):
    rows = []
    for d in DS:
        if d not in D:
            continue
        for c in ["data", "joint"]:
            for m, m0 in [("DA-AVQC", "DA-AVQC (dn=0.08)"), ("Static VQC", "Static VQC"),
                          ("SGD + ADWIN", "SGD + ADWIN"), ("SGD + KS trigger", "SGD + KS trigger")]:
                dj = [r[c][m]["acc_post"] for r in D[d]]
                ov = [r["main"][c][m0]["acc_post"] for r in P[d]]
                mo, lo, hi = mean_ci(ov); md_, ld, hd = mean_ci(dj)
                rows.append([d, c.replace("data", "data only"), m, f"{mo:.3f} [{lo:.3f}, {hi:.3f}] (n={len(ov)})",
                             f"{md_:.3f} [{ld:.3f}, {hd:.3f}] (n={len(dj)})", f"{(hi - lo):.3f} / {(hd - ld):.3f}"])
        # DA-AVQC minus SGD+KS under data-only drift on disjoint subsamples
        a = [r["data"]["DA-AVQC"]["acc_post"] for r in D[d]]; b = [r["data"]["SGD + KS trigger"]["acc_post"] for r in D[d]]
        x = paired(a, b)
        rows.append([d, "data only", "DA-AVQC minus SGD + KS (paired, disjoint)", "",
                     f"{x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]", f"t p = {x['t_p']:.3f}; W p = {x['w_p']:.3f}"])
    return rows


# ============================================================================ R4
def r4(L):
    rows = []
    for d in DS:
        if d not in L:
            continue
        for c, lab in [("nodrift", "no drift"), ("data", "data only"), ("joint", "joint")]:
            for m in ["DA-AVQC", "Static VQC", "SGD + ADWIN", "SGD + KS trigger"]:
                runs = [r[c][m] for r in L[d]]
                w = lambda a, b: [np.mean(x["acc"][a:b]) for x in runs]  # noqa: E731
                if c == "nodrift":
                    s1 = ci(w(0, 36)); s2 = s3 = "-"; sus = "-"; post_adapt = f"{np.mean([sum(x['adapt']) for x in runs]):.1f}"
                else:
                    s1, s2, s3 = ci(w(4, 12)), ci(w(12, 20)), ci(w(20, 36))
                    sus = summarise([stable(x["acc"], 4, 20, x["a_star"]) for x in runs], 16)
                    post_adapt = f"{np.mean([sum(x['adapt'][4:]) for x in runs]):.1f}"
                rows.append([d, lab, m, s1, s2, s3, sus, post_adapt])
    return rows


# ============================================================================ R5
def r5(F):
    """For every emerging-family result: AP must be >= prevalence-level baseline on average and TPR@5%FPR
    must be >= recall whenever FPR@0.5 <= 0.05 (monotonicity of the ROC).  Reports violations."""
    n = v1 = v2 = 0
    for d in F:
        for r in F[d]:
            for prev in ["0.5", "0.05", "0.01"]:
                for m, x in r[prev].items():
                    op = x["op"]; n += 1
                    if op["fpr"] <= 0.05 and op["tpr5"] + 1e-9 < op["recall"]:
                        v1 += 1
                    if op["ap"] + 1e-9 < float(prev) * 0.5:
                        v2 += 1
    return {"checked": n, "roc_monotonicity_violations": v1, "ap_below_half_prevalence": v2}


def figures(P, I, L):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    if L:
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
        col = {"DA-AVQC": "tab:blue", "Static VQC": "tab:red", "SGD + ADWIN": "tab:green", "SGD + KS trigger": "tab:orange"}
        for j, d in enumerate([x for x in DS if x in L]):
            for m, c in col.items():
                A = np.array([r["joint"][m]["acc"] for r in L[d]])
                ax[j].plot(A.mean(0), color=c, label=m, lw=1.4)
            ax[j].axvline(4, ls="--", color="k", lw=0.7); ax[j].axvline(20, ls="--", color="purple", lw=0.7)
            ax[j].set_title(f"{d}: 36-batch joint drift"); ax[j].set_xlabel("batch")
        ax[0].set_ylabel("prequential accuracy (mean of 10 seeds)"); ax[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "rev_long_streams.png"), dpi=150); plt.close(fig)
    if I:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        names = list(next(iter(I.values()))[0]["0.05"].keys())
        short = ["0.5", "val-cal.", "re-cal.", "cost-sens.", "cost+re-cal.", "static, val-cal."]
        for j, key in enumerate(["recall", "fpr"]):
            for k, d in enumerate([x for x in DS if x in I]):
                v = [np.mean([r["0.05"][n]["op"][key] for r in I[d]]) for n in names]
                ax[j].bar(np.arange(len(names)) + (k - 1) * 0.27, v, 0.27, label=d)
            ax[j].set_xticks(range(len(names))); ax[j].set_xticklabels(short, rotation=30, fontsize=7)
            ax[j].set_ylabel(f"post-onset {key} (5% prevalence)")
        ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(FIG, "rev_imbalance.png"), dpi=150); plt.close(fig)


def main():
    P, I, D, L = load("principal_"), load("rev_imbalance_"), load("rev_disjoint_"), load("rev_long_")
    F = load("family_")
    out = {}
    if P:
        out["R1_recovery"], out["R1_class"] = r1(P)
    if I:
        out["R2_imbalance"] = r2(I)
    if D:
        out["R3_disjoint"] = r3(D, P)
    if L:
        out["R4_long"] = r4(L)
    if F:
        out["R5_table23_check"] = r5(F)
    json.dump(out, open(os.path.join(ROOT, "results", "rev_tables.json"), "w"), indent=1)
    figures(P, I, L)
    print("wrote results/rev_tables.json", {k: (len(v) if isinstance(v, list) else v) for k, v in out.items()})


if __name__ == "__main__":
    main()
