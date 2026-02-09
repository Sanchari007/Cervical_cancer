import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import os


class HerlevDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform

        # Store base directory of the CSV
        self.base_dir = os.path.dirname(csv_file)

        # Convert labels to 0–5 (assuming CSV labels are 1–6)
        self.data["class"] = self.data["class"] - 1

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name = self.data.iloc[idx]["filename"]

        # 🔧 FIXED PATH (robust)
        img_path = os.path.join(self.base_dir, img_name)

        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")

        image = Image.open(img_path).convert("RGB")
        label = int(self.data.iloc[idx]["class"])

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)
