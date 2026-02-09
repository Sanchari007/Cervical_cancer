from torch.utils.data import DataLoader
from torchvision import transforms
from herlev_dataset import HerlevDataset


# --------------------
# Transforms
# --------------------
transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

transform_val = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------
# Dataloaders
# --------------------
def get_dataloaders(train_csv, val_csv, batch_size):
    """
    Returns train and validation dataloaders
    """

    train_dataset = HerlevDataset(
        csv_file=train_csv,
        transform=transform_train
    )

    val_dataset = HerlevDataset(
        csv_file=val_csv,
        transform=transform_val
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,      # ✅ MUST be 0 on Windows
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,      # ✅ MUST be 0 on Windows
        pin_memory=True
    )

    return train_loader, val_loader
