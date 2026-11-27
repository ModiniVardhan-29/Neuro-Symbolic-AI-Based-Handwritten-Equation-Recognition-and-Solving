from torchvision import datasets, transforms

transform = transforms.ToTensor()

train_dataset = datasets.EMNIST(
    root="./data",
    split="byclass",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.EMNIST(
    root="./data",
    split="byclass",
    train=False,
    download=True,
    transform=transform
)

print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))
print("Number of classes:", len(train_dataset.classes))
print("Classes:", train_dataset.classes)

print("EMNIST downloaded successfully!")