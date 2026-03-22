import os
import pandas as pd
from PIL import Image
from sklearn.preprocessing import LabelEncoder
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np


class CoinDataset(Dataset):
    def __init__(self, csv_path: str, img_dir: str, transform=None, label_encoder=None, is_test=False):
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.transform = transform
        self.is_test = is_test

        # Filtre les images manquantes
        self.extensions = [".jpg", ".jpeg", ".png", ".gif", ".bmp"]
        self.df = self.df[self.df["Id"].apply(lambda x: self._find_img_path(x) is not None)].reset_index(drop=True)
        print(f"Dataset chargé : {len(self.df)} images valides")

        if not is_test:
            self.le = label_encoder if label_encoder else LabelEncoder()
            if label_encoder is None:
                self.le.fit(self.df["Class"])
            self.labels = self.le.transform(self.df["Class"])
        else:
            self.le = label_encoder

    def _find_img_path(self, image_id):
        for ext in self.extensions:
            path = os.path.join(self.img_dir, str(image_id) + ext)
            if os.path.exists(path):
                return path
        return None


    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        image_id = self.df.iloc[idx]["Id"]
        img_path = self._find_img_path(image_id)

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        if self.is_test:
            return image, image_id

        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return image, label


    @property
    def num_classes(self):
        return len(self.le.classes_)


def get_transforms(train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(30),
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])



def get_dataloaders(
    train_csv: str,
    train_img_dir: str,
    batch_size: int = 32,
    val_split: float = 0.2,
    num_workers: int = 0,
):
    full_dataset = CoinDataset(
        csv_path=train_csv,
        img_dir=train_img_dir,
        transform=get_transforms(train=True),
    )

    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    train_subset, val_subset = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    # Le val subset doit utiliser les transforms de test (pas d'augmentation)
    val_subset.dataset = CoinDataset(
        csv_path=train_csv,
        img_dir=train_img_dir,
        transform=get_transforms(train=False),
        label_encoder=full_dataset.le,  # réutilise le même encodeur
    )

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, full_dataset.le, full_dataset.num_classes

