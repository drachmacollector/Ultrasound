"""
scripts/research/make_clinical_figures.py  (R8 O5: "what the AI sees" pictorial figure for the JAPI review)

Two example scans from the public African fetal-planes set (CC BY 4.0), chosen deterministically (first image_id,
sorted): one from Ghana with >= 2 detected caliper crosses, one from Malawi with on-screen text. Columns:
  1. the saved frame as stored (calipers, on-screen text, screen background)
  2. what the cleaning step detects: scan sector outline (green), on-screen text (blue), calipers (red)
  3. the cleaned image the B2 model sees (sector crop, calipers removed, aspect kept)
No file names, patient numbers or identifiers are drawn. Output: results/figures/clinical_fig_what_ai_sees.{pdf,png}
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.audit.plotting import INK, plt, save  # noqa: E402
from src.preprocess.clean import clean_image  # noqa: E402

META = Path("data/processed/metadata/external_metadata.parquet")


def pick() -> list[pd.Series]:
    m = pd.read_parquet(META)
    m = m[m["dataset"] == "african"].sort_values("image_id")
    return [m[(m["centre"] == "Ghana") & (m["n_crosses"] >= 2)].iloc[0],
            m[(m["centre"] == "Malawi") & (m["ui_area_frac"] > 0.001)].iloc[0]]


def overlay(gray: np.ndarray, masks: dict[str, np.ndarray]) -> np.ndarray:
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    edge = cv2.morphologyEx(masks["sector_clean"].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    rgb[edge > 0] = (40, 200, 90)
    rgb[cv2.dilate(masks["ui"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (42, 120, 214)
    rgb[cv2.dilate(masks["marker"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = (235, 60, 40)
    return rgb


def main() -> None:
    rows = pick()
    fig, axes = plt.subplots(len(rows), 3, figsize=(6.9, 2.35 * len(rows)))
    titles = ("Saved frame, as stored", "What the cleaning step finds", "What the AI is shown after cleaning")
    for i, r in enumerate(rows):
        gray = cv2.imread(str(r["image_path"]), cv2.IMREAD_GRAYSCALE)
        c = clean_image(gray, size=224)
        for j, img in enumerate((gray, overlay(gray, c.masks), c.letterbox)):
            ax = axes[i, j]
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(titles[j], fontsize=8, loc="left", color=INK)
        axes[i, 0].set_ylabel(f"Example {i + 1}", fontsize=8, color=INK)
    handles = [plt.Line2D([], [], color=(40 / 255, 200 / 255, 90 / 255), lw=3, label="scan sector (kept)"),
               plt.Line2D([], [], color=(42 / 255, 120 / 255, 214 / 255), lw=3, label="on-screen text (removed)"),
               plt.Line2D([], [], color=(235 / 255, 60 / 255, 40 / 255), lw=3, label="measurement calipers (painted out)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "clinical_fig_what_ai_sees", sources="African fetal planes (CC BY 4.0); src/preprocess/clean.py", dpi=300)
    print("wrote results/figures/clinical_fig_what_ai_sees.pdf/.png")


if __name__ == "__main__":
    main()
