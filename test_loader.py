from dataloaders import get_dataloaders

train_loader, _, _ = get_dataloaders()

images, labels = next(iter(train_loader))

print("Batch image shape:", images.shape)
print("Batch labels:", labels)
