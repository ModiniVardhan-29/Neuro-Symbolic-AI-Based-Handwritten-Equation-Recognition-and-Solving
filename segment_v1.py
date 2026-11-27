import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import (
    DataLoader, ConcatDataset, Subset, random_split
)

from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset

torch.manual_seed(42)

# All 65 character classes
CLASSES = (
    "0123456789"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "-+="
)

# Correct EMNIST image orientation
emnist_transform = transforms.Compose([
    transforms.Lambda(
        lambda img: img.transpose(Image.Transpose.TRANSPOSE)
    ),
    transforms.ToTensor()
])

# Operator image transformation
operator_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor()
])

# Load EMNIST
emnist_train = datasets.EMNIST(
    root="./data",
    split="byclass",
    train=True,
    download=False,
    transform=emnist_transform
)

emnist_test = datasets.EMNIST(
    root="./data",
    split="byclass",
    train=False,
    download=False,
    transform=emnist_transform
)

# Select a balanced subset for CPU training
def balanced_subset(dataset, samples_per_class):

    indices = []

    for label in range(62):

        available = torch.where(
            dataset.targets == label
        )[0]

        selected = available[
            torch.randperm(len(available))[:samples_per_class]
        ]

        indices.extend(selected.tolist())

    return Subset(dataset, indices)


letters_train = balanced_subset(emnist_train, 2000)
letters_test = balanced_subset(emnist_test, 400)

# Load mathematical operator images
class OperatorDataset(Dataset):

    def __init__(self):

        self.samples = []

        folders = [
            ("data/operators/minus", 62),
            ("data/operators/plus", 63),
            ("data/equal", 64)
        ]

        for folder, label in folders:

            for path in sorted(Path(folder).glob("*.png")):
                self.samples.append((path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        path, label = self.samples[index]

        with Image.open(path) as image:
            image = operator_transform(image)

        return image, label


operators = OperatorDataset()

operator_train, operator_test = random_split(
    operators, [14400, 3600]
)

# Combine all character datasets
train_data = ConcatDataset([
    letters_train,
    operator_train
])

test_data = ConcatDataset([
    letters_test,
    operator_test
])

train_loader = DataLoader(
    train_data,
    batch_size=128,
    shuffle=True
)

test_loader = DataLoader(
    test_data,
    batch_size=128,
    shuffle=False
)

# Upgraded CNN architecture
class CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),

            nn.Flatten(),

            nn.Linear(128 * 7 * 7, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 65)
        )

    def forward(self, x):
        return self.network(x)


model = CNN()

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 8

print("Training samples:", len(train_data))
print("Testing samples:", len(test_data))
print("Total classes:", len(CLASSES))
print("Training started...")

# Train model
for epoch in range(epochs):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    print(
        f"Epoch {epoch+1}/{epochs} | "
        f"Loss: {total_loss/len(train_loader):.4f} | "
        f"Accuracy: {100*correct/total:.2f}%"
    )

# Test model
model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

print(f"Test Accuracy: {100*correct/total:.2f}%")

# Save upgraded model separately
torch.save(
    model.state_dict(),
    "linear_cnn.pth"
)

print("Upgraded model saved successfully!")