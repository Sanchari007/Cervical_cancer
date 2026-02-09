import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from dataloaders import get_dataloaders


# --------------------
# Config
# --------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_CLASSES = 6
BATCH_SIZE = 16
EPOCHS = 25
LR = 1e-4

TRAIN_CSV = "data/Herlev/train.csv"
VAL_CSV   = "data/Herlev/val.csv"


# --------------------
# Validation function
# --------------------
def validate(model, dataloader, criterion):
    model.eval()

    correct = 0
    total = 0
    per_class_correct = [0] * NUM_CLASSES
    per_class_total = [0] * NUM_CLASSES

    running_loss = 0.0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()

            _, preds = torch.max(outputs, 1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

            for i in range(len(labels)):
                label = labels[i].item()
                pred = preds[i].item()
                per_class_total[label] += 1
                if label == pred:
                    per_class_correct[label] += 1

    recalls = [
        per_class_correct[i] / max(per_class_total[i], 1)
        for i in range(NUM_CLASSES)
    ]

    macro_recall = sum(recalls) / NUM_CLASSES
    val_acc = correct / total
    avg_loss = running_loss / len(dataloader)

    return val_acc, macro_recall, recalls, avg_loss


# --------------------
# Training
# --------------------
def main():
    print("🚀 Starting EfficientNet-B0 training")

    # Data
    train_loader, val_loader = get_dataloaders(
        train_csv=TRAIN_CSV,
        val_csv=VAL_CSV,
        batch_size=BATCH_SIZE
    )

    # Model
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)
    model = model.to(DEVICE)

    # Loss (FN-aware)
    class_weights = torch.tensor([1, 1, 1, 2, 3, 4], dtype=torch.float).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    best_val_recall = 0.0

    # Epoch loop
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)

        val_acc, macro_recall, recalls, val_loss = validate(
            model, val_loader, criterion
        )

        print(f"\nEpoch [{epoch+1}/{EPOCHS}]")
        print(f"Train Loss : {train_loss:.4f}")
        print(f"Val Loss   : {val_loss:.4f}")
        print(f"Val Acc    : {val_acc:.4f}")
        print(f"Macro Rec. : {macro_recall:.4f}")
        print(f"Per-class Recall: {recalls}")

        # Save best model (recall-driven → fewer false negatives)
        if macro_recall > best_val_recall:
            best_val_recall = macro_recall
            torch.save(model.state_dict(), "efficientnet_b0_best.pth")
            print("✅ Best model saved")


# --------------------
# Windows-safe entry
# --------------------
if __name__ == "__main__":
    main()
