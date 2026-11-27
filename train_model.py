import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, ConcatDataset, random_split

torch.manual_seed(42)

# Convert images into tensors
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor()
])

# Load MNIST digits
mnist_train = datasets.MNIST(
    root="./data",
    train=True,
    download=False,
    transform=transform
)

mnist_test = datasets.MNIST(
    root="./data",
    train=False,
    download=False,
    transform=transform
)

# Load mathematical operators
operators = datasets.ImageFolder(
    root="./data/operators",
    transform=transform,
    target_transform=lambda label: label + 10
)

# Split operator dataset
operator_train, operator_test = random_split(
    operators, [9600, 2400]
)

# Combine digits and operators
train_data = ConcatDataset([
    mnist_train, operator_train
])

test_data = ConcatDataset([
    mnist_test, operator_test
])

train_loader = DataLoader(
    train_data, batch_size=128, shuffle=True
)

test_loader = DataLoader(
    test_data, batch_size=128, shuffle=False
)

# Define CNN architecture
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

            nn.Flatten(),

            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(128, 12)
        )

    def forward(self, x):
        return self.network(x)


# Initialize model
model = CNN()

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(), lr=0.001
)

epochs = 5

print("Training started...")

# Train the CNN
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

    accuracy = 100 * correct / total

    print(
        f"Epoch {epoch+1}/{epochs} | "
        f"Loss: {total_loss/len(train_loader):.4f} | "
        f"Accuracy: {accuracy:.2f}%"
    )

# Evaluate model
model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()

        total += labels.size(0)

print(f"Test Accuracy: {100 * correct / total:.2f}%")

# Save trained model
torch.save(model.state_dict(), "arithmetic_cnn.pth")

print("Model saved successfully!")