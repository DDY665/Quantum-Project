"""
PyTorch Dataset and DataLoaders for 3-class pneumonia subtyping:
  0: NORMAL
  1: BACTERIAL_PNEUMONIA
  2: VIRAL_PNEUMONIA
"""
from pathlib import Path
import pandas as pd
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
import torch
from torch.utils.data import Dataset, DataLoader

from preprocessing.create_dataloaders import TRAIN_TRANSFORM, EVAL_TRANSFORM
from preprocessing.build_3class_manifest import LABEL_MAP_3CLASS, build_3class_manifests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR_3CLASS = PROJECT_ROOT / "data" / "processed" / "dataset_A_3class" / "splits"


class Pneumonia3ClassDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = Path(row["path"])
        label = LABEL_MAP_3CLASS[str(row["label"])]
        image = Image.open(img_path).convert("L")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def create_3class_dataloaders(batch_size: int = 32, num_workers: int = 0):
    if not (SPLITS_DIR_3CLASS / "train.csv").exists():
        build_3class_manifests()

    train_df = pd.read_csv(SPLITS_DIR_3CLASS / "train.csv")
    val_df = pd.read_csv(SPLITS_DIR_3CLASS / "val.csv")
    test_df = pd.read_csv(SPLITS_DIR_3CLASS / "test.csv")

    counts = train_df["label"].map(LABEL_MAP_3CLASS).value_counts().sort_index()
    total = float(counts.sum())
    # Inverse-frequency class weights normalized so mean weight = 1.0
    raw_w = [total / (3.0 * float(counts[c])) for c in (0, 1, 2)]
    mean_w = sum(raw_w) / 3.0
    class_weights = torch.tensor([w / mean_w for w in raw_w], dtype=torch.float32)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        Pneumonia3ClassDataset(train_df, transform=TRAIN_TRANSFORM),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        Pneumonia3ClassDataset(val_df, transform=EVAL_TRANSFORM),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        Pneumonia3ClassDataset(test_df, transform=EVAL_TRANSFORM),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader, test_loader, class_weights
