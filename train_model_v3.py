import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms

from torch.utils.data import (
    Dataset,
    DataLoader,
    ConcatDataset,
    Subset
)

from PIL import Image
from pathlib import Path

import time


# ==========================================
# 1. CONFIGURATION
# ==========================================

torch.manual_seed(42)
np.random.seed(42)

CLASSES = (
    "0123456789"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "-+="
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 15
BATCH_SIZE = 128
LEARNING_RATE = 0.0003

print("Device:", DEVICE)
print("Total classes:", len(CLASSES))


# ==========================================
# 2. CHARACTER NORMALIZATION
# ==========================================

def normalize_character(image):

    image = np.array(
        image.convert("L"),
        dtype=np.uint8
    )

    # Locate character pixels

    _, mask = cv2.threshold(
        image, 30, 255, cv2.THRESH_BINARY
    )

    points = cv2.findNonZero(mask)

    if points is None:

        return Image.fromarray(
            np.zeros((28, 28), dtype=np.uint8)
        )

    x, y, w, h = cv2.boundingRect(points)

    character = image[y:y+h, x:x+w]

    # Preserve aspect ratio

    scale = 20.0 / max(w, h)

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    resized = cv2.resize(
        character,
        (new_w, new_h),
        interpolation=cv2.INTER_LINEAR
    )

    canvas = np.zeros(
        (28, 28),
        dtype=np.uint8
    )

    x = (28 - new_w) // 2
    y = (28 - new_h) // 2

    canvas[y:y+new_h, x:x+new_w] = resized

    # Center-of-mass alignment

    moments = cv2.moments(canvas)

    if moments["m00"] != 0:

        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        matrix = np.float32([
            [1, 0, 13.5 - cx],
            [0, 1, 13.5 - cy]
        ])

        canvas = cv2.warpAffine(
            canvas,
            matrix,
            (28, 28)
        )

    return Image.fromarray(canvas)


# ==========================================
# 3. DATA AUGMENTATION
# ==========================================

def random_thickness(image):

    array = np.array(image)

    kernel = np.ones(
        (2, 2),
        dtype=np.uint8
    )

    probability = np.random.random()

    if probability < 0.20:

        array = cv2.dilate(
            array, kernel, iterations=1
        )

    elif probability < 0.30:

        thinner = cv2.erode(
            array, kernel, iterations=1
        )

        # Avoid removing thin characters

        if cv2.countNonZero(thinner) > 15:
            array = thinner

    return Image.fromarray(array)


train_transform = transforms.Compose([

    transforms.Lambda(normalize_character),

    transforms.RandomAffine(
        degrees=12,
        translate=(0.08, 0.08),
        scale=(0.85, 1.15),
        shear=8,
        interpolation=transforms.InterpolationMode.BILINEAR,
        fill=0
    ),

    transforms.Lambda(random_thickness),

    transforms.ToTensor()
])


evaluation_transform = transforms.Compose([

    transforms.Lambda(normalize_character),

    transforms.ToTensor()
])


# ==========================================
# 4. LOAD EMNIST DATASET
# ==========================================

emnist_train = datasets.EMNIST(
    root="./data",
    split="byclass",
    train=True,
    download=False
)

emnist_test = datasets.EMNIST(
    root="./data",
    split="byclass",
    train=False,
    download=False
)


# ==========================================
# 5. DATASET WRAPPER
# ==========================================

class TransformedDataset(Dataset):

    def __init__(
        self,
        dataset,
        transform,
        correct_orientation=False
    ):

        self.dataset = dataset
        self.transform = transform
        self.correct_orientation = correct_orientation

    def __len__(self):

        return len(self.dataset)

    def __getitem__(self, index):

        image, label = self.dataset[index]

        if self.correct_orientation:

            image = image.transpose(
                Image.Transpose.TRANSPOSE
            )

        image = self.transform(image)

        return image, label


# ==========================================
# 6. BALANCED TRAIN AND VALIDATION SPLIT
# ==========================================

train_indices = []
validation_indices = []
test_indices = []

for label in range(62):

    available = torch.where(
        emnist_train.targets == label
    )[0]

    available = available[
        torch.randperm(len(available))
    ]

    selected = available[:2500]

    validation_count = int(
        len(selected) * 0.20
    )

    validation_indices.extend(
        selected[:validation_count].tolist()
    )

    train_indices.extend(
        selected[validation_count:].tolist()
    )

    available_test = torch.where(
        emnist_test.targets == label
    )[0]

    available_test = available_test[
        torch.randperm(len(available_test))
    ]

    test_indices.extend(
        available_test[:400].tolist()
    )


letters_train = TransformedDataset(
    Subset(emnist_train, train_indices),
    train_transform,
    correct_orientation=True
)

letters_validation = TransformedDataset(
    Subset(emnist_train, validation_indices),
    evaluation_transform,
    correct_orientation=True
)

letters_test = TransformedDataset(
    Subset(emnist_test, test_indices),
    evaluation_transform,
    correct_orientation=True
)


# ==========================================
# 7. MATHEMATICAL OPERATOR DATASET
# ==========================================

class OperatorDataset(Dataset):

    def __init__(self, samples):

        self.samples = samples

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        path, label = self.samples[index]

        with Image.open(path) as image:

            image = image.convert("L")

        return image, label


operator_folders = [

    ("data/operators/minus", 62),
    ("data/operators/plus", 63),
    ("data/equal", 64)

]

operator_train_samples = []
operator_validation_samples = []
operator_test_samples = []

for folder, label in operator_folders:

    paths = sorted(
        Path(folder).glob("*.png")
    )

    if not paths:

        raise RuntimeError(
            f"No operator images found in {folder}"
        )

    order = torch.randperm(
        len(paths)
    ).tolist()

    paths = [paths[i] for i in order]

    n = len(paths)

    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)

    operator_train_samples.extend(
        (p, label)
        for p in paths[:train_end]
    )

    operator_validation_samples.extend(
        (p, label)
        for p in paths[train_end:validation_end]
    )

    operator_test_samples.extend(
        (p, label)
        for p in paths[validation_end:]
    )


operators_train = TransformedDataset(

    OperatorDataset(operator_train_samples),

    train_transform
)

operators_validation = TransformedDataset(

    OperatorDataset(operator_validation_samples),

    evaluation_transform
)

operators_test = TransformedDataset(

    OperatorDataset(operator_test_samples),

    evaluation_transform
)


# ==========================================
# 8. COMBINE DATASETS
# ==========================================

train_data = ConcatDataset([

    letters_train,
    operators_train

])

validation_data = ConcatDataset([

    letters_validation,
    operators_validation

])

test_data = ConcatDataset([

    letters_test,
    operators_test

])


train_loader = DataLoader(

    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

validation_loader = DataLoader(

    validation_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(

    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


print("\nTraining samples:", len(train_data))

print("Validation samples:", len(validation_data))

print("Testing samples:", len(test_data))


# ==========================================
# 9. CNN ARCHITECTURE
# ==========================================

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


model = CNN().to(DEVICE)


# ==========================================
# 10. LOAD EXISTING TRAINED MODEL
# ==========================================

model.load_state_dict(

    torch.load(
        "linear_cnn.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

print("\nExisting CNN loaded successfully!")
print("Fine-tuning will begin.")


# ==========================================
# 11. OPTIMIZER AND LEARNING RATE
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=0.0001
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(

    optimizer,

    mode="max",

    factor=0.5,

    patience=2
)


# ==========================================
# 12. EVALUATION FUNCTION
# ==========================================

def evaluate(loader):

    model.eval()

    correct = 0
    total = 0

    class_correct = torch.zeros(65)
    class_total = torch.zeros(65)

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

            labels_cpu = labels.cpu()

            matches = (
                predictions == labels
            ).cpu()

            class_total += torch.bincount(
                labels_cpu,
                minlength=65
            )

            class_correct += torch.bincount(
                labels_cpu[matches],
                minlength=65
            )

    accuracy = 100 * correct / total

    return accuracy, class_correct, class_total


# ==========================================
# 13. TRAINING
# ==========================================

best_accuracy = -1.0

print("\nTraining started...\n")

for epoch in range(EPOCHS):

    start_time = time.time()

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for batch, (images, labels) in enumerate(
        train_loader
    ):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        # Show progress during CPU training

        if (batch + 1) % 100 == 0:

            print(
                f"Epoch {epoch+1}/{EPOCHS} | "
                f"Batch {batch+1}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f}",
                flush=True
            )

    train_accuracy = 100 * correct / total

    validation_accuracy, _, _ = evaluate(
        validation_loader
    )

    scheduler.step(validation_accuracy)

    elapsed = time.time() - start_time

    print(
        f"\nEpoch {epoch+1}/{EPOCHS} | "
        f"Loss: {total_loss/len(train_loader):.4f} | "
        f"Train: {train_accuracy:.2f}% | "
        f"Validation: {validation_accuracy:.2f}% | "
        f"Time: {elapsed:.1f}s"
    )

    # Save only the best model

    if validation_accuracy > best_accuracy:

        best_accuracy = validation_accuracy

        torch.save(

            model.state_dict(),

            "linear_cnn_v3.pth"
        )

        print("Best model saved successfully!")

    print("-" * 65)


# ==========================================
# 14. TEST BEST MODEL
# ==========================================

model.load_state_dict(

    torch.load(
        "linear_cnn_v3.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

test_accuracy, class_correct, class_total = evaluate(
    test_loader
)

print("\nFINAL RESULTS")

print(
    f"Best Validation Accuracy: "
    f"{best_accuracy:.2f}%"
)

print(
    f"Test Accuracy: "
    f"{test_accuracy:.2f}%"
)


# ==========================================
# 15. PER-CHARACTER ACCURACY
# ==========================================

print("\nCharacter-wise Accuracy:")

for i, symbol in enumerate(CLASSES):

    if class_total[i] > 0:

        accuracy = (
            100 * class_correct[i]
            / class_total[i]
        ).item()

        print(
            f"{symbol}: {accuracy:.2f}%"
        )


# ==========================================
# 16. SAVE TRAINING COMPLETION
# ==========================================

print("\nTraining completed successfully!")

print("New model: linear_cnn_v3.pth")

print("Original model preserved: linear_cnn.pth")