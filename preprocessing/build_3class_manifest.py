"""
Phase 2 - Step 3a: Build 3-class Dataset A manifests (NORMAL, BACTERIAL_PNEUMONIA, VIRAL_PNEUMONIA)
preserving the exact train / val / test split boundaries of Phase 1 Dataset A (8,198 / 1,757 / 1,757).
"""
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LABEL_MAP_3CLASS = {
    "NORMAL": 0,
    "BACTERIAL_PNEUMONIA": 1,
    "VIRAL_PNEUMONIA": 2,
}

CLASS_NAMES_3CLASS = ["NORMAL", "BACTERIAL_PNEUMONIA", "VIRAL_PNEUMONIA"]


def infer_3class_label(row: pd.Series) -> str:
    if str(row["label"]) == "NON_PNEUMONIA" or str(row.get("original_label", "")) == "NORMAL":
        return "NORMAL"
    fname = Path(str(row["path"])).name.lower()
    if "bacteria" in fname:
        return "BACTERIAL_PNEUMONIA"
    if "virus" in fname:
        return "VIRAL_PNEUMONIA"
    raise ValueError(f"Cannot infer bacterial/viral subtype from filename: {row['path']}")


def build_3class_manifests() -> dict:
    src_splits_dir = PROJECT_ROOT / "data" / "processed" / "dataset_A" / "splits"
    dst_splits_dir = PROJECT_ROOT / "data" / "processed" / "dataset_A_3class" / "splits"
    dst_splits_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for split in ("train", "val", "test"):
        src_csv = src_splits_dir / f"{split}.csv"
        if not src_csv.exists():
            raise FileNotFoundError(f"Source split missing: {src_csv}")
        df = pd.read_csv(src_csv)
        df["binary_label"] = df["label"]
        df["label"] = df.apply(infer_3class_label, axis=1)
        df["label_id"] = df["label"].map(LABEL_MAP_3CLASS)
        df["dataset"] = "DATASET_A_3CLASS"

        dst_csv = dst_splits_dir / f"{split}.csv"
        df.to_csv(dst_csv, index=False)
        counts = df["label"].value_counts().to_dict()
        summary[split] = {"total": len(df), "counts": counts}
        print(f"[+] {split.upper():5s} ({len(df):5d}): {counts}")

    return summary


if __name__ == "__main__":
    build_3class_manifests()
