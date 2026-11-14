"""
scripts/research/e13_per100.py  (R8 O1, POST-HOC: the results "out of 100 scans", for physicians)

Translates existing per-image predictions into natural frequencies a clinician can read. For each model and set:

  correct        the AI names the correct view                                  (full 8-way argmax, collapsed)
  declined       the AI says "not a standard view" ('Other') for a true standard view: extra work, not harm
  wrong_anatomy  the AI names a different anatomy than the true one (absent class or wrong present class):
                 the silent error a clinician might not notice
  ai_alone_95    share of scans the AI could handle alone if trusted only when confident enough to be >= 95%
                 accurate on that set (coverage at 95% accuracy, max-softmax ranking); the rest need a human
                 NOTE: the threshold is chosen on the same set, so this is an optimistic, descriptive upper bound

All multiplied by 100 ("per 100 scans"). Sets: FPDB test (in distribution), HC18, UCL, African (and its centres),
pooled external. Models: legacy convnext_tiny (seed 42; the "typical published" model), R5 B0 and B2 for both
backbones (seed-averaged, 3 seeds). B2 - B0 differences are paired (same images). 95% patient-cluster bootstrap CIs
(B = 2000, seed 20261109).

Outputs: results/json/E13_per100.json, results/tables/E13_per100.md, results/figures/E13_per100_icons.pdf
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.eval import metrics as M  # noqa: E402
from src.eval.scoring import add_helper_columns, estimate_json  # noqa: E402
from src.eval.stats import RatioMetric, cluster_bootstrap, multi_seed_summary, paired_multi_seed  # noqa: E402

PREDS = Path("results/preds")
SETS = ("fpdb_test", "hc18", "ucl", "african")
EXTERNAL = ("hc18", "ucl", "african")
SEEDS = (11, 22, 33)
ARMS = {"b0": "B0 (plain resize)", "b2": "B2 (cleaned input)"}
BACKBONES = {"convnext_tiny": "convnext", "tf_efficientnetv2_s": "effv2s"}
LEGACY = "legacy_convnext_s42"
OUTCOMES = ("correct", "declined", "wrong_anatomy")
OUT_JSON = Path("results/json/E13_per100.json")
OUT_MD = Path("results/tables/E13_per100.md")


def prep(d: pd.DataFrame) -> pd.DataFrame:
    for c in d.select_dtypes("category").columns:
        d[c] = d[c].astype(str)
    d = add_helper_columns(d)
    d["correct"] = d["correct_full_i"]
    d["declined"] = d["err_other"]
    d["wrong_anatomy"] = (d["err_full"].astype(bool) & (d["pred_full"].astype(str) != "Other")).astype(np.int8)
    assert (d["correct"] + d["declined"] + d["wrong_anatomy"] == 1).all()
    return d.sort_values("image_id").reset_index(drop=True)


def load(run_id: str, kind: str) -> pd.DataFrame:
    if kind == "pooled_external":
        return prep(pd.concat([pd.read_parquet(PREDS / run_id / f"{ds}.parquet") for ds in EXTERNAL], ignore_index=True))
    return prep(pd.read_parquet(PREDS / run_id / f"{kind}.parquet"))


def ai_alone(d: pd.DataFrame) -> float:
    return M.coverage_at_accuracy(d["conf_full_summed"].to_numpy(np.float64), d["correct_full"].to_numpy(bool), 0.95)


METRICS = {**{o: RatioMetric(o, o) for o in OUTCOMES}, "ai_alone_95": ai_alone}


def per100(e: dict) -> dict:
    return {k: (100 * v if k in ("point", "lo", "hi", "delta") and v is not None else v) for k, v in e.items()}


def analyse() -> dict:
    res: dict = {"status": "post-hoc, descriptive (R8 O1)", "unit": "per 100 scans",
                 "definitions": {"correct": "AI names the correct view",
                                 "declined": "AI says 'not a standard view' for a true standard view (extra work)",
                                 "wrong_anatomy": "AI names a different anatomy (silent error)",
                                 "ai_alone_95": "scans the AI could handle alone at >=95% accuracy on that set "
                                                "(optimistic: threshold chosen on the same set)"},
                 "models": {}, "b2_minus_b0": {}}
    kinds = (*SETS, "pooled_external")
    res["models"]["legacy_convnext_tiny"] = {
        k: {m: per100(estimate_json(cluster_bootstrap(load(LEGACY, k), f))) for m, f in METRICS.items()} for k in kinds}
    for bb, short in BACKBONES.items():
        for arm in ARMS:
            res["models"][f"{arm}_{bb}"] = {}
        for k in kinds:
            fr = {arm: [load(f"{arm}_{short}_s{s}", k) for s in SEEDS] for arm in ARMS}
            for arm in ARMS:
                res["models"][f"{arm}_{bb}"][k] = {m: per100(estimate_json(multi_seed_summary(fr[arm], f)))
                                                   for m, f in METRICS.items()}
            res["b2_minus_b0"].setdefault(bb, {})[k] = {
                m: per100(estimate_json(paired_multi_seed(fr["b0"], fr["b2"], f))) for m, f in METRICS.items()}
    # African centres (low-resource settings), legacy and B2 convnext
    afr = {"legacy_convnext_tiny": [load(LEGACY, "african")],
           "b2_convnext_tiny": [load(f"b2_convnext_s{s}", "african") for s in SEEDS]}
    res["african_by_centre"] = {}
    for name, frames in afr.items():
        for c in sorted(frames[0]["centre"].unique()):
            sub = [f[f["centre"] == c].reset_index(drop=True) for f in frames]
            res["african_by_centre"].setdefault(c, {})[name] = {
                o: per100(estimate_json(multi_seed_summary(sub, RatioMetric(o, o)) if len(sub) > 1
                                        else cluster_bootstrap(sub[0], RatioMetric(o, o)))) for o in OUTCOMES}
    return res


def f(e: dict, sign: bool = False) -> str:
    pt = e.get("delta", e.get("point"))
    s = "+" if sign else ""
    return f"{pt:{s}.0f} [{e['lo']:{s}.0f}, {e['hi']:{s}.0f}]"


def markdown(res: dict) -> str:
    names = {"fpdb_test": "Training hospital (FPDB test)", "hc18": "HC18 (Netherlands)", "ucl": "UCL (UK)",
             "african": "African centres", "pooled_external": "All new sites"}
    L = ["# E13: results per 100 scans (post-hoc, descriptive)", "",
         "Correct / declined ('not a standard view') / wrong anatomy add to 100. 'AI alone at 95%' = scans the AI "
         "could handle alone if trusted only when confident (optimistic upper bound). 95% patient-cluster CIs.", ""]
    for mk, m in res["models"].items():
        L += [f"## {mk}", "", "| set | correct | declined | wrong anatomy | AI alone at 95% |", "|---|---|---|---|---|"]
        for k, r in m.items():
            L.append(f"| {names[k]} | {f(r['correct'])} | {f(r['declined'])} | {f(r['wrong_anatomy'])} | {f(r['ai_alone_95'])} |")
        L.append("")
    L += ["## B2 − B0, per 100 scans (paired)", "", "| backbone | set | correct | declined | wrong anatomy | AI alone at 95% |",
          "|---|---|---|---|---|---|"]
    for bb, per in res["b2_minus_b0"].items():
        for k, r in per.items():
            L.append(f"| {bb} | {names[k]} | {f(r['correct'], True)} | {f(r['declined'], True)} | "
                     f"{f(r['wrong_anatomy'], True)} | {f(r['ai_alone_95'], True)} |")
    L += ["", "## African centres (per 100 scans)", "", "| centre | model | correct | declined | wrong anatomy |", "|---|---|---|---|---|"]
    for c, per in res["african_by_centre"].items():
        for name, r in per.items():
            L.append(f"| {c} | {name} | {f(r['correct'])} | {f(r['declined'])} | {f(r['wrong_anatomy'])} |")
    L.append("")
    return "\n".join(L)


def figure(res: dict) -> None:
    """Icon arrays: 100 scans from new sites, legacy model vs cleaned-input model (convnext)."""
    from src.audit.plotting import INK, NEUTRAL, SERIES, plt, save

    panels = [("legacy_convnext_tiny", "Typical published model"), ("b2_convnext_tiny", "Same design, cleaned input (B2)")]
    colours = {"correct": "#d9d7d0", "declined": SERIES[0], "wrong_anatomy": SERIES[1]}
    labels = {"correct": "correct view", "declined": "AI declines ('not a standard view') – extra work",
              "wrong_anatomy": "AI names the wrong anatomy – silent error"}
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.4))
    for ax, (mk, title) in zip(axes, panels):
        r = res["models"][mk]["pooled_external"]
        counts = [int(round(r[o]["point"])) for o in OUTCOMES]
        counts[0] = 100 - counts[1] - counts[2]
        cols = sum(([colours[o]] * n for o, n in zip(OUTCOMES, counts)), [])
        for i, c in enumerate(cols):
            y, x = divmod(i, 10)
            ax.add_patch(plt.Circle((x, 9 - y), 0.38, color=c, ec="white", lw=0.5))
        ax.set_xlim(-0.6, 9.6)
        ax.set_ylim(-0.6, 9.6)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{title}\n{counts[0]} correct · {counts[1]} declined · {counts[2]} wrong", fontsize=8,
                     loc="left", color=INK)
    handles = [plt.Line2D([], [], marker="o", ls="", color=colours[o], ms=7, label=labels[o]) for o in OUTCOMES]
    fig.legend(handles=handles, loc="lower center", ncol=1, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Out of 100 fetal scans from hospitals and machines the AI never saw", fontsize=9, x=0.02, ha="left",
                 color=INK)
    fig.tight_layout(rect=(0, 0.14, 1, 0.95))
    _ = NEUTRAL
    save(fig, "E13_per100_icons", sources="results/json/E13_per100.json", dpi=300)


def main() -> None:
    res = analyse()
    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    OUT_MD.write_text(markdown(res), encoding="utf-8")
    figure(res)
    print(markdown(res))


if __name__ == "__main__":
    main()
