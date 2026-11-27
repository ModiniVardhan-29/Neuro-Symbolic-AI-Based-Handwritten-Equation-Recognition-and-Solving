import cv2
import torch
import torch.nn as nn
import numpy as np
import re

# Same CNN architecture used during training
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


# Load trained model
model = CNN()

model.load_state_dict(
    torch.load(
        "arithmetic_cnn.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# Class labels in training order
classes = "0123456789-+"

# Load processed image
image = cv2.imread("processed.png", 0)

if image is None:
    print("Processed image not found.")
    exit()

binary = cv2.bitwise_not(image)

# Detect individual characters
num_labels, labels, stats, centroids = (
    cv2.connectedComponentsWithStats(binary, connectivity=8)
)

height, width = binary.shape
characters = []

for i in range(1, num_labels):

    x, y, w, h, area = stats[i]

    if area < 30:
        continue

    if x <= 2 or y <= 2:
        continue

    if x + w >= width - 2 or y + h >= height - 2:
        continue

    if h > height * 0.85:
        continue

    characters.append((x, y, w, h))

characters.sort(key=lambda box: box[0])

expression = ""

output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

for x, y, w, h in characters:

    character = binary[y:y+h, x:x+w]

    # Resize while preserving character shape
    scale = 20 / max(w, h)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(
        character,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    # Center character in a 28x28 image
    canvas = np.zeros((28, 28), dtype=np.uint8)

    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    canvas[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = resized

    # Convert image into tensor
    tensor = torch.from_numpy(canvas).float() / 255.0

    tensor = tensor.unsqueeze(0).unsqueeze(0)

    # Predict character
    with torch.no_grad():

        prediction = model(tensor)

        probabilities = torch.softmax(prediction, dim=1)

        confidence, index = probabilities.max(dim=1)

    symbol = classes[index.item()]

    expression += symbol

    print(
        f"Recognized: {symbol} | "
        f"Confidence: {confidence.item()*100:.2f}%"
    )

    # Display prediction above character
    cv2.rectangle(
        output, (x, y), (x+w, y+h),
        (0, 255, 0), 2
    )

    cv2.putText(
        output, symbol,
        (x, max(15, y-10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 0, 255), 2
    )

print("\nRecognized Expression:", expression)

# Validate and solve addition/subtraction
if re.fullmatch(r"\d+(?:[+-]\d+)+", expression):

    terms = re.findall(r"[+-]?\d+", expression)

    result = sum(int(term) for term in terms)

    print("Answer:", result)

else:
    print("Invalid expression. Please capture again.")

cv2.imshow("AI Recognition", output)

cv2.waitKey(0)
cv2.destroyAllWindows()