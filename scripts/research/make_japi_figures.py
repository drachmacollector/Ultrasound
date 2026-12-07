"""
scripts/research/make_japi_figures.py  (JAPI submission figures)

JAPI asks that no title or descriptive text be inscribed on an illustration: legends go on a separate page.
This script redraws the three manuscript figures with panel letters only (A, B, ...), no titles, keys,
captions or file names. Colours and panel contents are explained in the figure legends of
docs/research/templates/JAPI_SUBMISSION.template.md.

  Figure 1  what the software sees     (same images and cleaning as make_clinical_figures.py)
  Figure 2  out of 100 scans           (results/json/E13_per100.json, as in e13_per100.figure)
  Figure 3  heat-map examples          (same picks as r4_summarise.fig_grid)

Output: results/figures/japi/Figure_{1,2,3}.{png,tif,pdf}  (300 dpi PNG/TIFF).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
from src.audit.plotting import SERIES, plt  # noqa: E402
from src.preprocess.clean import clean_image  # noqa: E402

OUT = Path("results/figures/japi")
DPI = 300
LETTERS = "ABCDEF"


def letter(ax, k: int) -> None:
    # outside the image, top-left, so no part of the scan (e.g. on-screen text) is hidden
    ax.text(0.0, 1.01, LETTERS[k], transform=ax.transAxes, ha="left", va="bottom", fontsize=11, fontweight="bold",
            color="black")


def save(fig, n: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"Figure_{n}"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tif"), dpi=DPI, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(f"wrote {stem}.png/.tif/.pdf")


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, Path(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def figure1() -> None:
    mcf = _load("scripts/research/make_clinical_figures.py", "mcf")
    rows = mcf.pick()
    fig, axes = plt.subplots(len(rows), 3, figsize=(6.9, 2.3 * len(rows)))
    k = 0
    for i, r in enumerate(rows):
        gray = cv2.imread(str(r["image_path"]), cv2.IMREAD_GRAYSCALE)
        c = clean_image(gray, size=224)
        for j, img in enumerate((gray, mcf.overlay(gray, c.masks), c.letterbox)):
            ax = axes[i, j]
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            letter(ax, k)
            k += 1
    fig.tight_layout()
    save(fig, 1)


def figure2() -> None:
    res = json.loads(Path("results/json/E13_per100.json").read_text(encoding="utf-8"))
    outcomes = ("correct", "declined", "wrong_anatomy")
    colours = {"correct": "#d9d7d0", "declined": SERIES[0], "wrong_anatomy": SERIES[1]}
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.3))
    for k, (ax, mk) in enumerate(zip(axes, ("legacy_convnext_tiny", "b2_convnext_tiny"))):
        r = res["models"][mk]["pooled_external"]
        counts = [int(round(r[o]["point"])) for o in outcomes]
        counts[0] = 100 - counts[1] - counts[2]
        cols = sum(([colours[o]] * n for o, n in zip(outcomes, counts)), [])
        for i, c in enumerate(cols):
            y, x = divmod(i, 10)
            ax.add_patch(plt.Circle((x, 9 - y), 0.38, color=c, ec="white", lw=0.5))
        ax.set_xlim(-0.6, 9.6)
        ax.set_ylim(-0.6, 10.4)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(-0.5, 10.3, LETTERS[k], ha="left", va="top", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, 2)


def figure3() -> None:
    r4s = _load("scripts/research/r4_summarise.py", "r4s")

    def strip_and_save(fig, stem):   # replaces r4s.save: drop titles and caption, add panel letters
        for t in list(fig.texts):
            t.remove()
        for k, ax in enumerate(fig.axes[:6]):
            ax.set_title("")
            letter(ax, k)
        fig.tight_layout()
        save(fig, 3)

    r4s.save = strip_and_save
    r4s.fig_grid("gradcam")


def main() -> None:
    figure1()
    figure2()
    figure3()


if __name__ == "__main__":
    main()
