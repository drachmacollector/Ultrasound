"""
src/data/dataset.py

FocalPlanesDataset reads a frozen FPDB split CSV and returns (image_tensor, label_idx) for
training. Evaluation reads images through src/eval/datasets.py instead.

validate_external_manifest checks the external test manifests built by
scripts/build_external_manifests.py, and refuses images that come from FPDB.

CANONICAL_CLASSES is the single source of truth for the label -> index mapping
across training, evaluation and analysis.
"""
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from src.data.paths import fpdb_image_id, norm_path
from src.data.transforms import get_eval_transform, gray_to_rgb
from src.preprocess.caliper_aug import CaliperAug
from src.preprocess.pipeline import check_mode, is_letterbox, load_prepared

# Single source of truth for label ordering (index = model output position).
CANONICAL_CLASSES = [
    "Brain_Trans_cerebellum",   # 0
    "Brain_Trans_thalamic",     # 1
    "Brain_Trans_ventricular",  # 2
    "Fetal_abdomen",            # 3
    "Fetal_femur",              # 4
    "Fetal_thorax",             # 5
    "Maternal_cervix",          # 6
    "Other",                    # 7
]

CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(CANONICAL_CLASSES)}
NUM_CLASSES = len(CANONICAL_CLASSES)


class FocalPlanesDataset(Dataset):
    """Dataset backed by a frozen FPDB split CSV (train.csv / val.csv / test.csv).

    Args:
        csv_path: Path to the split CSV file.
        transform: albumentations pipeline. If None, uses get_eval_transform().
        preprocess_mode: ``resize`` reads the original image; any other mode reads its cache
            (``src.preprocess.pipeline.load_prepared``): the E4 modes pre-resized, the letterbox
            modes as native-scale sector crops with their sector mask.
        img_size: model input size (selects the E4 cache folder).
        caliper_aug: R5.2 synthetic calipers, drawn on the native-scale letterbox crop inside its
            sector before ``transform`` (training only). The RNG is drawn from numpy's global
            state, which ``worker_init_fn`` seeds per worker.
    """

    def __init__(
        self,
        csv_path: str | Path,
        transform: Callable | None = None,
        preprocess_mode: str = "resize",
        img_size: int = 224,
        caliper_aug: CaliperAug | None = None,
    ):
        check_mode(preprocess_mode)
        if caliper_aug is not None and not is_letterbox(preprocess_mode):
            raise ValueError("caliper augmentation needs a letterbox mode (sector mask at native scale)")
        self.df = pd.read_csv(csv_path)
        self.transform = transform if transform is not None else get_eval_transform()
        self.preprocess_mode = preprocess_mode
        self.img_size = img_size
        self.caliper_aug = caliper_aug

        unknown = set(str(x) for x in self.df["plane_label"].unique()) - set(CANONICAL_CLASSES)
        if unknown:
            raise ValueError(
                f"CSV contains unknown labels not in CANONICAL_CLASSES: {unknown}. "
                f"Expected: {CANONICAL_CLASSES}"
            )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        gray, sector = load_prepared(self.preprocess_mode, self.img_size, "fpdb", fpdb_image_id(row["image_path"]),
                                     norm_path(row["image_path"]))
        if self.caliper_aug is not None:
            gray = self.caliper_aug(gray, sector, np.random.default_rng(np.random.randint(0, 2**31 - 1)))
        img = gray_to_rgb(gray)  # HxWx3 uint8
        label_idx = CLASS_TO_IDX[str(row["plane_label"])]
        tensor = self.transform(image=img)["image"]  # [3, H, W] float32, normalized
        return tensor, label_idx


EXTERNAL_REQUIRED_COLUMNS: tuple[str, ...] = (
    "image_path", "image_id", "dataset", "patient_id", "centre", "device", "plane_label_collapsed",
)
EXTERNAL_ALLOWED_LABELS: frozenset[str] = frozenset({"Head", "Abdomen", "Femur", "Thorax"})


def validate_external_manifest(df: pd.DataFrame, name: str = "manifest",
                               required: tuple[str, ...] = EXTERNAL_REQUIRED_COLUMNS) -> None:
    """Raise ValueError unless ``df`` is an admissible external test manifest.

    FP/MULTICENTRE landmark images are FPDB images (or come from the FPDB centre) and must
    never be used as an external set.
    """
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{name}: missing columns {sorted(missing)}")
    forbidden = df["image_path"].map(
        lambda p: any(part in ("FP", "MULTICENTRE") for part in norm_path(p).parts)
    )
    if forbidden.any():
        raise ValueError(f"{name}: FP/MULTICENTRE images must never be used as an external set")
    unknown = set(df["plane_label_collapsed"]) - EXTERNAL_ALLOWED_LABELS
    if unknown:
        raise ValueError(f"{name}: unexpected labels {unknown}")
