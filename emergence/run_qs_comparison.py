"""How does the effectiveness of each strategy change when quorum sensing is added?

    python run_qs_comparison.py          (from emergence/; ~10-15 min on 12 cores)

4 strategies x 4 QS conditions x 3 seeds = 48 runs of 36 h (no video):
    strategies:  neither (control), share (a), pause (b, with relay), both
    conditions:
        no_qs        paper lactonase - QS never switches on; strategies work for every cell
        qs_gated_partial  lactonase / 100: about half the colony is quorate, and the strategies
                     are QS-gated (this is where gating actually restricts anything)
        qs_gated     lactonase / 1000 (fully quorate within ~3 h) and the strategies are QS-gated:
                     food is shared only between quorate cells, and only quorate fed cells
                     relay the starvation signal
        qs_gated_swarm  qs_gated + QS-ON cells move more (qs_motility_on)
Built-in negative control: for the "neither" strategy, qs_gated changes only the chemistry,
never the cells, so it must match no_qs exactly.

Writes results/qs_comparison.md, results/qs_comparison.npz and two figures in
visualizations/figures/ (qs_comparison_timeseries.png, qs_comparison_bars.png).
"""

import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qs_emergence.engine import run_emergence
from qs_emergence.params import DEFAULT, STAGE1_RUNS

HERE = Path(__file__).parent
SEEDS = (0, 1, 2)
STRATEGIES = {"neither": "control", "share": "(a) sharing", "pause": "(b) pause + relay", "both": "(a) + (b)"}
CONDITIONS = {
    "no_qs": ("no QS (paper lactonase)", {}),
    "qs_gated_partial": ("QS gates, partly quorate (lactonase / 100)",
                         dict(gamma_LU=DEFAULT.gamma_LU / 100, qs_gate_share=True, qs_gate_relay=True)),
    "qs_gated": ("QS gates, fully quorate (lactonase / 1000)", dict(gamma_LU=DEFAULT.gamma_LU / 1000,
                                               qs_gate_share=True, qs_gate_relay=True)),
    "qs_gated_swarm": ("QS gates + QS swarming", dict(gamma_LU=DEFAULT.gamma_LU / 1000,
                                                      qs_gate_share=True, qs_gate_relay=True,
                                                      qs_motility_on=True)),
}
COLORS = {"no_qs": "#555555", "qs_gated_partial": "#e0a020", "qs_gated": "#1f77b4", "qs_gated_swarm": "#d62728"}
KEYS = ("t", "n_agents", "n_starving", "food_centre", "S_centre", "n_contact", "activation_mean",
        "births", "deaths")


def one_run(job: tuple) -> tuple:
    """Run one (strategy, condition, seed) and return its time series.

    Input:  job = (strategy, condition, seed).
    Output: (job, dict of arrays for KEYS).
    Steps:  1) start from the Stage 1 strategy's Params, 2) apply the condition's changes and
            the seed, 3) run_emergence without video, 4) keep only the series.
    Types:  tuple[str, str, int] -> tuple[tuple, dict[str, ndarray]].
    Role:   one cell of the comparison grid; run in parallel by main().
    """
    strategy, condition, seed = job
    p = STAGE1_RUNS[strategy].with_changes(seed=seed, **CONDITIONS[condition][1])
    h = run_emergence(p)
    return job, {k: h[k] for k in KEYS}


def metrics(h: dict) -> dict:
    """Effectiveness numbers for one run.

    Input:  h (series from one_run).
    Output: dict of floats.
    Steps:  1) values at 36 h (end), 2) peak starving and when starvation began (first time
            more than 1% of cells are starving), 3) mean QS activation at 24 and 36 h, 4) deaths.
    Types:  dict -> dict[str, float].
    Role:   defines "effectiveness": fewer starving cells, more food at the centre, earlier
            or later collapse, growth, fragmentation, and whether QS was ON.
    """
    t = h["t"]
    frac = h["n_starving"] / np.maximum(h["n_agents"], 1)
    onset = t[np.argmax(frac > 0.01)] if (frac > 0.01).any() else np.nan
    i24 = int(np.argmin(np.abs(t - 24)))
    return {"cells": h["n_agents"][-1], "starving": h["n_starving"][-1],
            "starving_frac": frac[-1], "peak_starving": h["n_starving"].max(),
            "onset_h": onset, "food_centre": h["food_centre"][-1], "S_centre": h["S_centre"][-1],
            "islands": h["n_contact"][-1], "qs_on_24h": h["activation_mean"][i24],
            "qs_on_36h": h["activation_mean"][-1], "deaths": h["deaths"].sum()}


def fmt(vals) -> str:
    """'mean ± sd' over seeds (nan-aware)."""
    v = np.array(vals, float)
    if np.isnan(v).all():
        return "never"
    s = f"{np.nanmean(v):.3g} ± {np.nanstd(v):.2g}"
    return s + (f" ({np.isnan(v).sum()} never)" if np.isnan(v).any() else "")


def main() -> None:
    """Run all 36 jobs in parallel, then write the table and figures."""
    jobs = [(s, c, seed) for s in STRATEGIES for c in CONDITIONS for seed in SEEDS]
    t0 = time.time()
    with Pool(min(12, len(jobs))) as pool:
        results = dict(pool.map(one_run, jobs))
    print(f"{len(jobs)} runs in {time.time() - t0:.0f} s")

    np.savez_compressed(HERE / "results" / "qs_comparison.npz",
                        **{f"{s}__{c}__{seed}__{k}": v for (s, c, seed), h in results.items()
                           for k, v in h.items()})
    M = {job: metrics(h) for job, h in results.items()}

    cols = [("cells", "cells at 36 h"), ("starving_frac", "starving fraction at 36 h"),
            ("onset_h", "starvation onset (h)"), ("food_centre", "centre food at 36 h"),
            ("S_centre", "centre nutrient at 36 h"), ("islands", "islands at 36 h"),
            ("qs_on_24h", "mean QS activation at 24 h"), ("qs_on_36h", "mean QS activation at 36 h")]
    lines = ["# Does adding quorum sensing change how well each strategy works?", "",
             f"Mean ± sd over seeds {list(SEEDS)}; 36 h runs. Generated by `run_qs_comparison.py`.", "",
             "| strategy | condition | " + " | ".join(c[1] for c in cols) + " |",
             "|---|---|" + "---|" * len(cols)]
    for s, slab in STRATEGIES.items():
        for c, (clab, _) in CONDITIONS.items():
            row = [fmt([M[(s, c, seed)][k] for seed in SEEDS]) for k, _ in cols]
            lines.append(f"| {slab} | {clab} | " + " | ".join(row) + " |")
    same = all(np.array_equal(results[("neither", "no_qs", sd)]["n_agents"],
                              results[("neither", "qs_gated", sd)]["n_agents"]) for sd in SEEDS)
    lines += ["", f"Negative control (control strategy, no QS vs QS gated, cell counts identical "
                  f"for every seed): **{'PASS' if same else 'FAIL'}**"]
    (HERE / "results" / "qs_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    figs = HERE / "visualizations" / "figures"
    # --- time series: rows = readouts, columns = strategies; mean line, min-max band over seeds
    rows = [("n_starving", "starving cells"), ("food_centre", "centre food reserve"),
            ("n_agents", "cells"), ("activation_mean", "mean QS activation")]
    fig, ax = plt.subplots(len(rows), len(STRATEGIES), figsize=(17, 13), sharex=True)
    for j, (s, slab) in enumerate(STRATEGIES.items()):
        for i, (k, klab) in enumerate(rows):
            a = ax[i, j]
            for c, (clab, _) in CONDITIONS.items():
                Y = np.array([results[(s, c, sd)][k] for sd in SEEDS], float)
                t = results[(s, c, SEEDS[0])]["t"]
                a.plot(t, Y.mean(0), color=COLORS[c], label=clab)
                a.fill_between(t, Y.min(0), Y.max(0), color=COLORS[c], alpha=0.15, lw=0)
            if i == 0:
                a.set_title(slab, fontsize=13)
            if j == 0:
                a.set_ylabel(klab)
            if i == len(rows) - 1:
                a.set_xlabel("t (h)")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("Strategies with and without quorum sensing (line = mean of 3 seeds, band = range)",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(figs / "qs_comparison_timeseries.png", dpi=110)
    plt.close(fig)

    # --- bars: key effectiveness numbers at 36 h
    bar_keys = [("starving_frac", "starving fraction at 36 h (lower = better)"),
                ("food_centre", "centre food at 36 h (higher = better)"),
                ("cells", "cells at 36 h (growth)"), ("qs_on_36h", "mean QS activation at 36 h")]
    fig, ax = plt.subplots(1, len(bar_keys), figsize=(18, 4.6))
    x = np.arange(len(STRATEGIES))
    w = 0.2
    for a, (k, klab) in zip(ax, bar_keys):
        for n, (c, (clab, _)) in enumerate(CONDITIONS.items()):
            v = np.array([[M[(s, c, sd)][k] for sd in SEEDS] for s in STRATEGIES], float)
            a.bar(x + (n - 1.5) * w, v.mean(1), w, yerr=v.std(1), color=COLORS[c], label=clab, capsize=2)
        a.set_xticks(x, list(STRATEGIES.values()), fontsize=9)
        a.set_title(klab, fontsize=11)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(figs / "qs_comparison_bars.png", dpi=110)
    plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
