"""DA-AVQC desktop GUI (tkinter + matplotlib).

Tabs
  1. Datasets      - download / status / class distributions and split sizes (Tables 1-2)
  2. Live stream   - train a VQC and run one prequential stream interactively: accuracy per batch,
                     KS statistic vs delta_d, probe divergence vs delta_n, adaptation events
  3. Experiments   - run the paper's experiment suites in the background and aggregate them
  4. Results       - browse every generated table and figure
  5. Paper vs ours - side-by-side comparison of headline numbers
Run:  python gui.py
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
RESULTS = os.path.join(ROOT, "results")
PY = sys.executable


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("DA-AVQC - Drift-Aware Adaptive Variational Quantum Classifier for Intrusion Detection")
        self.geometry("1320x860")
        self.q = queue.Queue()
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Treeview", rowheight=22, font=("Segoe UI", 9))
        style.configure("Head.TLabel", font=("Segoe UI", 13, "bold"))
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        self.tab_data = ttk.Frame(nb); nb.add(self.tab_data, text="  1. Datasets  ")
        self.tab_live = ttk.Frame(nb); nb.add(self.tab_live, text="  2. Live stream  ")
        self.tab_exp = ttk.Frame(nb); nb.add(self.tab_exp, text="  3. Experiments  ")
        self.tab_res = ttk.Frame(nb); nb.add(self.tab_res, text="  4. Results (tables & figures)  ")
        self.tab_cmp = ttk.Frame(nb); nb.add(self.tab_cmp, text="  5. Paper vs reproduction  ")
        self._build_data(); self._build_live(); self._build_exp(); self._build_res(); self._build_cmp()
        self.after(150, self._poll)

    # ------------------------------------------------------------------ helpers
    def _poll(self):
        try:
            while True:
                fn, args = self.q.get_nowait()
                fn(*args)
        except queue.Empty:
            pass
        self.after(150, self._poll)

    def ui(self, fn, *args):
        self.q.put((fn, args))

    @staticmethod
    def _log(widget, text):
        widget.configure(state="normal"); widget.insert("end", text); widget.see("end"); widget.configure(state="disabled")

    @staticmethod
    def _textbox(parent, h=10):
        fr = ttk.Frame(parent)
        t = tk.Text(fr, height=h, wrap="word", font=("Consolas", 9), state="disabled")
        sb = ttk.Scrollbar(fr, command=t.yview); t.configure(yscrollcommand=sb.set)
        t.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        return fr, t

    def _run_proc(self, args, out_widget, done=None):
        def work():
            self.ui(self._log, out_widget, f"$ {' '.join(args)}\n")
            p = subprocess.Popen([PY, "-u", *args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            for line in p.stdout:
                self.ui(self._log, out_widget, line)
            p.wait()
            self.ui(self._log, out_widget, f"[exit code {p.returncode}]\n\n")
            if done:
                self.ui(done)
        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------ 1. datasets
    def _build_data(self):
        f = self.tab_data
        ttk.Label(f, text="Datasets (public; fetched by download_data.py)", style="Head.TLabel").pack(anchor="w", padx=10, pady=8)
        self.ds_tree = ttk.Treeview(f, columns=("file", "status", "size"), show="headings", height=7)
        for c, w in [("file", 520), ("status", 120), ("size", 140)]:
            self.ds_tree.heading(c, text=c); self.ds_tree.column(c, width=w)
        self.ds_tree.pack(fill="x", padx=10)
        bar = ttk.Frame(f); bar.pack(fill="x", padx=10, pady=6)
        ttk.Button(bar, text="Download / verify datasets", command=self._download).pack(side="left")
        ttk.Button(bar, text="Refresh status", command=self._refresh_ds).pack(side="left", padx=6)
        ttk.Button(bar, text="Compute Tables 1-2 (seed 0)", command=self._tables12).pack(side="left", padx=6)
        self.split_tree = ttk.Treeview(f, show="headings", height=6)
        self.split_tree.pack(fill="x", padx=10, pady=6)
        fr, self.ds_log = self._textbox(f, 14); fr.pack(fill="both", expand=True, padx=10, pady=6)
        self._refresh_ds()

    def _refresh_ds(self):
        files = ["KDDTrain+.txt", "KDDTest+.txt", "UNSW_NB15_training-set.csv", "train_test_network.csv",
                 "ciciot_benign.csv", "ciciot_ddos.csv"]
        self.ds_tree.delete(*self.ds_tree.get_children())
        for fn in files:
            p = os.path.join(ROOT, "data", fn)
            ok = os.path.exists(p)
            self.ds_tree.insert("", "end", values=(p, "present" if ok else "MISSING", f"{os.path.getsize(p):,}" if ok else "-"))

    def _download(self):
        self._run_proc(["download_data.py"], self.ds_log, self._refresh_ds)

    def _tables12(self):
        def work():
            try:
                from da_avqc.data import make_split, DATASETS
                rows = []
                for d in DATASETS:
                    self.ui(self._log, self.ds_log, f"building split for {d} ...\n")
                    i = make_split(d, 0).info
                    rows.append((d, f"{i['records_in_file']:,}", f"{i['benign_in_file']:,} / {i['attack_in_file']:,}",
                                 f"{i['subsample_benign']:,} / {i['subsample_attack']:,}", f"{i['balanced_each']:,} each",
                                 i["raw_features"], f"{i['pool']} ({i['pool_attack']} att.)", f"{i['val']} ({i['val_attack']} att.)",
                                 f"{i['stream_source']:,} -> 1,440"))
                self.ui(self._fill_split, rows)
            except Exception as e:  # shown to the user
                self.ui(self._log, self.ds_log, f"ERROR: {e}\n")
        threading.Thread(target=work, daemon=True).start()

    def _fill_split(self, rows):
        cols = ("Dataset", "Records", "Benign/attack in file", "Subsample b/a", "Balanced", "Raw feat.", "Pool", "Validation", "Stream")
        t = self.split_tree
        t.delete(*t.get_children()); t["columns"] = cols
        for c in cols:
            t.heading(c, text=c); t.column(c, width=140)
        for r in rows:
            t.insert("", "end", values=r)

    # ------------------------------------------------------------------ 2. live stream
    def _build_live(self):
        f = self.tab_live
        left = ttk.Frame(f, padding=8); left.pack(side="left", fill="y")
        right = ttk.Frame(f); right.pack(side="right", fill="both", expand=True)
        self.v = {}

        def row(label, key, widget):
            ttk.Label(left, text=label).pack(anchor="w", pady=(6, 0))
            widget.pack(fill="x"); self.v[key] = widget

        def combo(values, default):
            c = ttk.Combobox(left, values=values, state="readonly", width=26); c.set(default); return c

        def spin(a, b, inc, default):
            s = ttk.Spinbox(left, from_=a, to=b, increment=inc, width=26); s.set(default); return s

        row("Dataset", "ds", combo(["NSL-KDD", "UNSW-NB15", "ToN-IoT"], "NSL-KDD"))
        row("Seed", "seed", spin(0, 99, 1, 0))
        row("Drift condition", "cond", combo(["joint", "data", "noise", "nodrift", "posterior"], "joint"))
        row("Device threshold delta_n", "dn", spin(0.02, 0.3, 0.01, 0.08))
        row("Recovery tolerance eps", "eps", spin(0.01, 0.2, 0.01, 0.05))
        row("Label delay d (batches)", "delay", spin(0, 4, 1, 0))
        row("Noise exponent n", "nexp", spin(1, 12, 1, 6))
        row("Layer selection", "strat", combo(["fi", "fixed_first", "fixed_last", "random", "gradnorm", "full", "cold"], "fi"))
        row("Layers updated m", "m", spin(1, 3, 1, 2))
        self.errmon = tk.BooleanVar(value=False)
        ttk.Checkbutton(left, text="ADWIN error monitor (extension)", variable=self.errmon).pack(anchor="w", pady=6)
        ttk.Label(left, text="Compare with").pack(anchor="w")
        self.cmp = {k: tk.BooleanVar(value=True) for k in ["Static VQC", "SGD + ADWIN", "SGD + KS trigger"]}
        for k, var in self.cmp.items():
            ttk.Checkbutton(left, text=k, variable=var).pack(anchor="w")
        self.run_btn = ttk.Button(left, text="Train & run stream", command=self._run_live)
        self.run_btn.pack(fill="x", pady=10)
        self.prog = ttk.Progressbar(left, mode="indeterminate"); self.prog.pack(fill="x")
        self.fig = Figure(figsize=(9, 6.4), dpi=96)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        NavigationToolbar2Tk(self.canvas, right).update()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        fr, self.live_log = self._textbox(right, 9); fr.pack(fill="x")

    def _run_live(self):
        try:
            cfg = dict(ds=self.v["ds"].get(), seed=int(self.v["seed"].get()), cond=self.v["cond"].get(),
                       dn=float(self.v["dn"].get()), eps=float(self.v["eps"].get()), delay=int(self.v["delay"].get()),
                       nexp=float(self.v["nexp"].get()), strat=self.v["strat"].get(), m=int(self.v["m"].get()),
                       err=self.errmon.get(), cmp=[k for k, v in self.cmp.items() if v.get()])
        except ValueError as e:
            messagebox.showerror("Invalid input", str(e)); return
        self.run_btn.configure(state="disabled"); self.prog.start(12)

        def work():
            try:
                import time
                import torch
                torch.set_num_threads(2)
                from da_avqc.data import make_split, make_stream
                from da_avqc import learners as Lr
                L = lambda s: self.ui(self._log, self.live_log, s + "\n")  # noqa: E731
                t0 = time.time()
                sp = make_split(cfg["ds"], cfg["seed"]); st = make_stream(sp, cfg["cond"], cfg["seed"])
                L(f"[{cfg['ds']} seed {cfg['seed']}] pool {len(sp.pool_y)}, validation {len(sp.val_y)}, "
                  f"stream 12 x 120, condition = {cfg['cond']}")
                L("training VQC (6 qubits, 3 strongly-entangling layers, 54 parameters, 45 Adam epochs) ...")
                model = Lr.train_vqc(sp, cfg["seed"])
                a_q = Lr.vqc_reference(model, sp, cfg["seed"], n_exp=cfg["nexp"])
                L(f"  done in {time.time() - t0:.1f}s; held-out pre-drift reference a* = {a_q:.3f}")
                res = {"DA-AVQC": Lr.run_vqc(model, sp, st, a_q, seed=cfg["seed"], delta_n=cfg["dn"], eps=cfg["eps"],
                                             delay=cfg["delay"], n_exp=cfg["nexp"], strategy=cfg["strat"], m=cfg["m"],
                                             error_monitor=cfg["err"])}
                if "Static VQC" in cfg["cmp"]:
                    res["Static VQC"] = Lr.run_vqc(model, sp, st, a_q, seed=cfg["seed"], mode="static", eps=cfg["eps"], n_exp=cfg["nexp"])
                if any(c.startswith("SGD") for c in cfg["cmp"]):
                    clf = Lr.train_sgd(sp, cfg["seed"]); a_s = Lr.sgd_reference(clf, sp)
                    for c, trig in [("SGD + ADWIN", "adwin"), ("SGD + KS trigger", "ks")]:
                        if c in cfg["cmp"]:
                            res[c] = Lr.run_sgd(clf, sp, st, a_s, trigger=trig, seed=cfg["seed"], delay=cfg["delay"], eps=cfg["eps"])
                self.ui(self._show_live, res, st, cfg)
            except Exception as e:
                import traceback
                self.ui(self._log, self.live_log, "ERROR:\n" + traceback.format_exc())
            finally:
                self.ui(self._live_done)
        threading.Thread(target=work, daemon=True).start()

    def _live_done(self):
        self.prog.stop(); self.run_btn.configure(state="normal")

    def _show_live(self, res, st, cfg):
        self.fig.clear()
        ax1 = self.fig.add_subplot(3, 1, 1); ax2 = self.fig.add_subplot(3, 1, 2, sharex=ax1); ax3 = self.fig.add_subplot(3, 1, 3, sharex=ax1)
        col = {"DA-AVQC": "tab:blue", "Static VQC": "tab:red", "SGD + ADWIN": "tab:green", "SGD + KS trigger": "tab:orange"}
        for k, r in res.items():
            ax1.plot(r["acc"], marker="o", ms=4, label=k, color=col[k])
        da = res["DA-AVQC"]
        ax1.axhline(da["a_star"] - cfg["eps"], ls=":", color="grey", label="a* - eps")
        for i, a in enumerate(da["adapt"]):
            if a:
                ax1.axvline(i, color="tab:blue", alpha=0.12, lw=6)
        if cfg["cond"] in ("data", "joint", "posterior"):
            ax1.axvline(4, ls="--", color="k", lw=0.8)
        if cfg["cond"] in ("noise", "joint"):
            ax1.axvline(8, ls="--", color="purple", lw=0.8)
        ax1.set_ylabel("prequential accuracy"); ax1.legend(fontsize=7, ncol=3); ax1.set_ylim(0, 1.02)
        ax1.set_title(f"{cfg['ds']} | {cfg['cond']} drift | shaded = DA-AVQC adaptation after scoring the batch", fontsize=9)
        ax2.plot(da["ks"], "s-", color="tab:brown"); ax2.axhline(0.15, ls="--", color="tab:brown")
        ax2.set_ylabel("max KS (data)")
        ax3.plot(da["div"], "^-", color="tab:purple"); ax3.axhline(cfg["dn"], ls="--", color="tab:purple")
        ax3.set_ylabel("probe divergence"); ax3.set_xlabel("batch")
        self.fig.tight_layout(); self.canvas.draw()
        L = lambda s: self._log(self.live_log, s + "\n")  # noqa: E731
        L(f"{'model':<18}{'acc all':>9}{'post-onset':>12}{'recovered':>11}{'R':>6}{'AORCnorm':>10}{'adapt':>7}{'circuit evals':>15}")
        for k, r in res.items():
            L(f"{k:<18}{r['acc_all']:>9.3f}{r['acc_post']:>12.3f}{str(r['recovered']):>11}{str(r['R']):>6}"
              f"{(r['aorc'] if r['aorc'] is not None else float('nan')):>10.3f}{r['adapt_events']:>7}{r['circuit_evals']:>15,}")
        L(f"DA-AVQC: data flags {da['d_flags']}, hardware flags {da['n_flags']}, error-monitor flags {da['e_flags']}, "
          f"layers chosen per event: {[l for l in da['layers'] if l]}\n")

    # ------------------------------------------------------------------ 3. experiments
    def _build_exp(self):
        f = self.tab_exp
        ttk.Label(f, text="Reproduce the paper's experiments", style="Head.TLabel").pack(anchor="w", padx=10, pady=8)
        bar = ttk.Frame(f); bar.pack(fill="x", padx=10)
        ttk.Label(bar, text="Suite").pack(side="left")
        self.suite = ttk.Combobox(bar, values=["all", "principal", "real", "family", "threshold", "timing", "aer"], state="readonly", width=12)
        self.suite.set("all"); self.suite.pack(side="left", padx=4)
        ttk.Label(bar, text="Seeds").pack(side="left", padx=(12, 0))
        self.nseeds = ttk.Spinbox(bar, from_=1, to=10, width=5); self.nseeds.set(10); self.nseeds.pack(side="left", padx=4)
        ttk.Label(bar, text="Workers").pack(side="left", padx=(12, 0))
        self.nwork = ttk.Spinbox(bar, from_=1, to=64, width=5); self.nwork.set(max(1, (os.cpu_count() or 2) - 1)); self.nwork.pack(side="left", padx=4)
        ttk.Button(bar, text="Run suite", command=self._run_suite).pack(side="left", padx=10)
        ttk.Button(bar, text="Aggregate tables & figures", command=self._aggregate).pack(side="left")
        ttk.Label(f, text="Finished jobs are skipped on re-run (results/raw/*.json), so a run can be resumed.\n"
                          "Full suite with 10 seeds: roughly 15-30 min on 16 cores.").pack(anchor="w", padx=10, pady=4)
        fr, self.exp_log = self._textbox(f, 30); fr.pack(fill="both", expand=True, padx=10, pady=6)

    def _run_suite(self):
        self._run_proc(["experiments.py", "--suite", self.suite.get(), "--seeds", self.nseeds.get(), "--workers", self.nwork.get()],
                       self.exp_log, self._aggregate)

    def _aggregate(self):
        self._run_proc(["aggregate.py"], self.exp_log, self._reload_results)

    # ------------------------------------------------------------------ 4. results
    def _build_res(self):
        f = self.tab_res
        pw = ttk.PanedWindow(f, orient="horizontal"); pw.pack(fill="both", expand=True)
        left = ttk.Frame(pw); pw.add(left, weight=1)
        right = ttk.Frame(pw); pw.add(right, weight=4)
        ttk.Button(left, text="Reload", command=self._reload_results).pack(fill="x")
        self.res_list = tk.Listbox(left, font=("Segoe UI", 9), exportselection=False)
        self.res_list.pack(fill="both", expand=True)
        self.res_list.bind("<<ListboxSelect>>", self._show_result)
        self.res_note = ttk.Label(right, text="", wraplength=950, justify="left"); self.res_note.pack(anchor="w", padx=6, pady=4)
        self.res_frame = ttk.Frame(right); self.res_frame.pack(fill="both", expand=True)
        self._items = []
        self._reload_results()

    def _reload_results(self):
        self.res_list.delete(0, "end"); self._items = []
        tj = os.path.join(RESULTS, "tables.json")
        if os.path.exists(tj):
            self._tables = json.load(open(tj))
            for k in self._tables:
                self._items.append(("table", k)); self.res_list.insert("end", k[:70])
        figdir = os.path.join(RESULTS, "figures")
        if os.path.isdir(figdir):
            for fn in sorted(os.listdir(figdir), key=lambda s: int("".join(c for c in s.split("_")[0] if c.isdigit()) or 0)):
                if fn.endswith(".png"):
                    self._items.append(("fig", fn)); self.res_list.insert("end", "Figure: " + fn)
        if not self._items:
            self.res_list.insert("end", "(no results yet - run tab 3)")
        self._fill_cmp()

    def _show_result(self, _evt=None):
        sel = self.res_list.curselection()
        if not sel or sel[0] >= len(self._items):
            return
        kind, key = self._items[sel[0]]
        for w in self.res_frame.winfo_children():
            w.destroy()
        if kind == "table":
            T = self._tables[key]
            self.res_note.configure(text=key)
            cols = [f"c{i}" for i in range(len(T["headers"]))]
            tv = ttk.Treeview(self.res_frame, columns=cols, show="headings")
            for c, h in zip(cols, T["headers"]):
                tv.heading(c, text=h); tv.column(c, width=max(90, min(300, 9 * len(h))), anchor="w")
            for r in T["rows"]:
                tv.insert("", "end", values=r)
            xs = ttk.Scrollbar(self.res_frame, orient="horizontal", command=tv.xview)
            ys = ttk.Scrollbar(self.res_frame, orient="vertical", command=tv.yview)
            tv.configure(xscrollcommand=xs.set, yscrollcommand=ys.set)
            ys.pack(side="right", fill="y"); xs.pack(side="bottom", fill="x"); tv.pack(fill="both", expand=True)
        else:
            self.res_note.configure(text=key)
            img = tk.PhotoImage(file=os.path.join(RESULTS, "figures", key))
            w = self.res_frame.winfo_width() or 1000
            if img.width() > w > 100:
                img = img.subsample(int(img.width() / w) + 1)
            lab = ttk.Label(self.res_frame, image=img); lab.image = img; lab.pack()

    # ------------------------------------------------------------------ 5. comparison
    def _build_cmp(self):
        f = self.tab_cmp
        ttk.Label(f, text="Headline numbers: paper vs this reproduction", style="Head.TLabel").pack(anchor="w", padx=10, pady=8)
        self.cmp_tree = ttk.Treeview(f, columns=("q", "paper", "ours"), show="headings")
        for c, h, w in [("q", "Quantity", 640), ("paper", "Paper", 220), ("ours", "This run", 260)]:
            self.cmp_tree.heading(c, text=h); self.cmp_tree.column(c, width=w)
        self.cmp_tree.pack(fill="both", expand=True, padx=10, pady=6)
        ttk.Label(f, text="The 'This run' column is read from results/comparison.json (written by aggregate.py).",
                  wraplength=1100).pack(anchor="w", padx=10, pady=4)

    def _fill_cmp(self):
        if not hasattr(self, "cmp_tree"):
            return
        self.cmp_tree.delete(*self.cmp_tree.get_children())
        p = os.path.join(RESULTS, "comparison.json")
        if not os.path.exists(p):
            return
        for r in json.load(open(p)):
            self.cmp_tree.insert("", "end", values=(r["quantity"], r["paper"], r["ours"]))


if __name__ == "__main__":
    App().mainloop()
