import cv2
import numpy as np
import torch
import torch.nn as nn
import re

CLASSES = "0123456789-+"


# CNN architecture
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


# Load trained CNN
model = CNN()

model.load_state_dict(
    torch.load(
        "arithmetic_cnn.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()


# Load processed image
image = cv2.imread("processed.png", 0)

if image is None:
    print("Image not found")
    exit()

binary = cv2.bitwise_not(image)

height, width = binary.shape


# Remove background noise
n, labels, stats, _ = cv2.connectedComponentsWithStats(
    binary, connectivity=8
)

clean = np.zeros_like(binary)

for i in range(1, n):

    x, y, w, h, area = stats[i]

    if area < 10:
        continue

    if x <= 2 or y <= 2:
        continue

    if x + w >= width - 2:
        continue

    if y + h >= height - 2:
        continue

    if h > height * 0.85:
        continue

    clean[labels == i] = 255


# Segment characters
projection = np.any(clean > 0, axis=0)

regions = []
start = None

for x in range(width):

    if projection[x] and start is None:
        start = x

    elif not projection[x] and start is not None:
        regions.append((start, x))
        start = None

if start is not None:
    regions.append((start, width))


# Merge small gaps
merged = []

for x1, x2 in regions:

    if merged and x1 - merged[-1][1] <= 2:
        merged[-1] = (merged[-1][0], x2)

    else:
        merged.append((x1, x2))


# Recognize characters
expression = ""

output = cv2.cvtColor(
    cv2.bitwise_not(clean),
    cv2.COLOR_GRAY2BGR
)

for x1, x2 in merged:

    region = clean[:, x1:x2]

    points = cv2.findNonZero(region)

    if points is None:
        continue

    x, y, w, h = cv2.boundingRect(points)

    character = region[y:y+h, x:x+w]

    if cv2.countNonZero(character) < 30:
        continue

    # Resize character
    scale = 20 / max(w, h)

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    resized = cv2.resize(
        character,
        (new_w, new_h)
    )

    canvas = np.zeros((28, 28), dtype=np.uint8)

    cx = (28 - new_w) // 2
    cy = (28 - new_h) // 2

    canvas[cy:cy+new_h, cx:cx+new_w] = resized

    tensor = torch.from_numpy(canvas).float() / 255

    tensor = tensor.unsqueeze(0).unsqueeze(0)

    # CNN prediction
    with torch.no_grad():

        prediction = model(tensor)

        index = prediction.argmax(dim=1).item()

    symbol = CLASSES[index]

    expression += symbol

    # Draw bounding box
    cv2.rectangle(
        output,
        (x1+x, y),
        (x1+x+w, y+h),
        (0, 255, 0),
        2
    )

    cv2.putText(
        output,
        symbol,
        (x1+x, max(15, y-10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )


# Calculate addition and subtraction
if re.fullmatch(
    r"[+-]?\d+(?:[+-]\d+)+",
    expression
):

    numbers = re.findall(
        r"[+-]?\d+", expression
    )

    answer = str(sum(int(n) for n in numbers))

else:
    answer = "Invalid expression"


print("Recognized Expression:", expression)
print("Answer:", answer)


# Display result
result = cv2.copyMakeBorder(
    output,
    0, 100, 0, max(0, 600-output.shape[1]),
    cv2.BORDER_CONSTANT,
    value=(255, 255, 255)
)

cv2.putText(
    result,
    "Expression: " + expression,
    (15, output.shape[0] + 35),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 0, 0),
    2
)

cv2.putText(
    result,
    "Answer: " + answer,
    (15, output.shape[0] + 75),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 150, 0),
    2
)

cv2.imshow("Handwritten Arithmetic Solver", result)

cv2.waitKey(0)
cv2.destroyAllWindows()