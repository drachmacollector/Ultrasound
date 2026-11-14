"""
scripts/research/e12_caliper_stress.py  (R8 O2 / E12, POST-HOC: measurement calipers on the saved frame)

A sonologist places calipers to measure (BPD, HC, AC, FL) and the frame is often saved with them. Does that change
what an AI says about the same scan? Two directions, same scans with and without markers:

  (a) ADD: synthetic caliper markers (R5.2 drawing code, p = 1, 2-4 '+'/'x' markers, optional dotted line, inside the
      imaging sector; deterministic per image) on every FPDB test scan (the training hospital, where the models
      otherwise do well).
  (b) REMOVE: detected caliper markers (R1 detector) inpainted on the external scans that carry them
      (HC18 + UCL + African, ``marker_area_frac > 0``).

Models: the six legacy architectures (seed 42; ``checkpoints/``, read only) and R5 B0 (plain resize, both backbones,
3 seeds). These are the "typical" recipes (no input cleaning). Cleaning-trained models (B2) see marker-inpainted,
caliper-augmented input by design and are compared via the R7 marker split instead.

Per 100 scans: answer changed (pred_full differs), correct -> wrong, wrong -> correct, and accuracy before/after
(paired). 95% patient-cluster bootstrap CIs (B = 2000, seed 20261109).

  --predict   GPU, one job at a time; perturbed predictions go to results/preds/<run_id>/<set>__perturb-<kind>.parquet
  --score     results/json/E12.json, results/tables/E12.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.audit.perturb import CaliperAdd, MarkerInpaint  # noqa: E402
from src.eval.scoring import estimate_json  # noqa: E402
from src.eval.stats import RatioMetric, cluster_bootstrap  # noqa: E402

PREDS = Path("results/preds")
LEGACY = {"convnext_tiny": "convnext", "tf_efficientnetv2_s": "effv2s", "repvgg_a1": "repvgga1",
          "repvgg_a2": "repvgga2", "mobilenetv3_large_100": "mnv3l", "efficientnet_lite0": "efflite0"}
R5 = {"convnext_tiny": "convnext", "tf_efficientnetv2_s": "effv2s"}
SEEDS = (11, 22, 33)
EXTERNAL = ("hc18", "ucl", "african")
EXT_META = Path("data/processed/metadata/external_metadata.parquet")
OUT_JSON = Path("results/json/E12.json")
OUT_MD = Path("results/tables/E12.md")


def models() -> list[tuple[str, Path, str]]:
    """(run_id, checkpoint, group)."""
    out = [(f"legacy_{s}_s42", Path("checkpoints") / bb / "best.pt", "legacy") for bb, s in LEGACY.items()]
    out += [(f"b0_{s}_s{seed}", Path("runs") / f"b0_{s}_s{seed}" / "best.pt", f"b0_{bb}")
            for bb, s in R5.items() for seed in SEEDS]
    return out


def run_predictions(num_workers: int) -> None:
    from src.eval.predict import predict

    jobs = [("fpdb_test", CaliperAdd())] + [(ds, MarkerInpaint()) for ds in EXTERNAL]
    for rid, ckpt, _ in models():
        for ds, fn in jobs:
            if (PREDS / rid / f"{ds}__{fn.variant}.parquet").exists():
                continue
            predict(ckpt, ds, PREDS / rid, run_id=rid, perturb=fn, variant=fn.variant, num_workers=num_workers)
        print(f"  {rid}", flush=True)


def load(path: Path) -> pd.DataFrame:
    d = pd.read_parquet(path, columns=["image_id", "patient_id", "pred_full", "correct_full"])
    for c in ("image_id", "patient_id", "pred_full"):
        d[c] = d[c].astype(str)
    return d.sort_values("image_id").reset_index(drop=True)


def paired(rid: str, sets: tuple[str, ...], variant: str, keep: set[str] | None = None) -> pd.DataFrame:
    a = pd.concat([load(PREDS / rid / f"{ds}.parquet") for ds in sets], ignore_index=True)
    b = pd.concat([load(PREDS / rid / f"{ds}__{variant}.parquet") for ds in sets], ignore_index=True)
    m = a.merge(b[["image_id", "pred_full", "correct_full"]], on="image_id", suffixes=("", "_p"), validate="1:1")
    if keep is not None:
        m = m[m["image_id"].isin(keep)].reset_index(drop=True)
    c0, c1 = m["correct_full"].astype(bool), m["correct_full_p"].astype(bool)
    m["changed"] = (m["pred_full"] != m["pred_full_p"]).astype(np.int8)
    m["correct_to_wrong"] = (c0 & ~c1).astype(np.int8)
    m["wrong_to_correct"] = (~c0 & c1).astype(np.int8)
    m["acc_before"] = c0.astype(np.int8)
    m["acc_after"] = c1.astype(np.int8)
    m["acc_delta"] = m["acc_after"] - m["acc_before"]
    return m


STATS = ("changed", "correct_to_wrong", "wrong_to_correct", "acc_before", "acc_after", "acc_delta")


def summarise(frames: list[pd.DataFrame]) -> dict:
    """Mean over runs of the per-run rate, with a joint patient-cluster bootstrap (one draw for all runs)."""
    from src.eval.stats import multi_seed_summary

    out = {}
    for s in STATS:
        e = (multi_seed_summary(frames, RatioMetric(s, s)) if len(frames) > 1
             else cluster_bootstrap(frames[0], RatioMetric(s, s)))
        out[s] = {k: (100 * v if k in ("point", "lo", "hi") else v) for k, v in estimate_json(e).items()}
    return out


def score() -> dict:
    meta = pd.read_parquet(EXT_META, columns=["image_id", "marker_area_frac", "dataset"])
    marked = set(meta.loc[meta["marker_area_frac"] > 0, "image_id"].astype(str))
    res: dict = {"status": "post-hoc (R8 E12)", "unit": "per 100 scans",
                 "n_external_with_markers": len(marked),
                 "external_with_markers_by_set": meta[meta["marker_area_frac"] > 0]["dataset"].value_counts().to_dict(),
                 "add": {}, "remove": {}}
    groups: dict[str, list[str]] = {}
    for rid, _, g in models():
        groups.setdefault(g, []).append(rid)
    for g, rids in groups.items():
        add = [paired(r, ("fpdb_test",), CaliperAdd().variant) for r in rids]
        rem = [paired(r, EXTERNAL, MarkerInpaint().variant, keep=marked) for r in rids]
        res["add"][g] = {"n_runs": len(rids), "n_scans": len(add[0]), **summarise(add)}
        res["remove"][g] = {"n_runs": len(rids), "n_scans": len(rem[0]), **summarise(rem)}
        if g == "legacy":
            res["add_by_model"] = {r: summarise([f]) for r, f in zip(rids, add)}
            res["remove_by_model"] = {r: summarise([f]) for r, f in zip(rids, rem)}
    return res


def fmt(e: dict) -> str:
    return f"{e['point']:.1f} [{e['lo']:.1f}, {e['hi']:.1f}]"


def markdown(res: dict) -> str:
    L = ["# E12: measurement calipers on the saved frame (post-hoc)", "",
         "Per 100 scans; 'legacy' = mean of the six legacy architectures; 'b0_*' = mean of 3 seeds. 95% patient-cluster CIs.", "",
         "## (a) Calipers ADDED to clean training-hospital scans (FPDB test)", "",
         "| models | scans | answer changed | correct → wrong | wrong → correct | accuracy before | accuracy after |",
         "|---|---|---|---|---|---|---|"]
    for g, r in res["add"].items():
        L.append(f"| {g} | {r['n_scans']} | {fmt(r['changed'])} | {fmt(r['correct_to_wrong'])} | {fmt(r['wrong_to_correct'])} | "
                 f"{fmt(r['acc_before'])} | {fmt(r['acc_after'])} |")
    L += ["", f"## (b) Detected calipers REMOVED from external scans that carry them ({res['n_external_with_markers']} scans)", "",
          "| models | scans | answer changed | correct → wrong | wrong → correct | accuracy before | accuracy after |",
          "|---|---|---|---|---|---|---|"]
    for g, r in res["remove"].items():
        L.append(f"| {g} | {r['n_scans']} | {fmt(r['changed'])} | {fmt(r['correct_to_wrong'])} | {fmt(r['wrong_to_correct'])} | "
                 f"{fmt(r['acc_before'])} | {fmt(r['acc_after'])} |")
    L += ["", "## Per legacy architecture", "", "| model | added: changed | added: correct → wrong | removed: changed | removed: wrong → correct |",
          "|---|---|---|---|---|"]
    for r in res["add_by_model"]:
        a, b = res["add_by_model"][r], res["remove_by_model"][r]
        L.append(f"| {r} | {fmt(a['changed'])} | {fmt(a['correct_to_wrong'])} | {fmt(b['changed'])} | {fmt(b['wrong_to_correct'])} |")
    L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4)
    a = ap.parse_args()
    if a.predict:
        run_predictions(a.num_workers)
    if a.score:
        res = score()
        OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
        OUT_MD.write_text(markdown(res), encoding="utf-8")
        print(markdown(res))


if __name__ == "__main__":
    main()
