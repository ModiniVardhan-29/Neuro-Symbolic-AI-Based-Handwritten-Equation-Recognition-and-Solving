import cv2
import numpy as np
import torch
import torch.nn as nn
import sympy as sp
import re


# Character classes
ARITHMETIC_CLASSES = "0123456789-+"

LINEAR_CLASSES = (
    "0123456789"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "-+="
)


# Original arithmetic CNN
class ArithmeticCNN(nn.Module):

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


# Upgraded linear equation CNN
class LinearCNN(nn.Module):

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


# Load both trained models
arithmetic_model = ArithmeticCNN()

arithmetic_model.load_state_dict(
    torch.load(
        "arithmetic_cnn.pth",
        map_location="cpu",
        weights_only=True
    )
)

linear_model = LinearCNN()

linear_model.load_state_dict(
    torch.load(
        "linear_cnn.pth",
        map_location="cpu",
        weights_only=True
    )
)

arithmetic_model.eval()
linear_model.eval()


# Load processed image
image = cv2.imread("processed.png", 0)

if image is None:
    print("Processed image not found.")
    exit()

binary = cv2.bitwise_not(image)

height, width = binary.shape


# Remove unwanted background components
num_labels, labels, stats, _ = (
    cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
)

clean = np.zeros_like(binary)

for i in range(1, num_labels):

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


# Improved vertical projection segmentation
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


# Merge disconnected strokes
merged = []

for x1, x2 in regions:

    if merged and x1 - merged[-1][1] <= 2:
        merged[-1] = (merged[-1][0], x2)

    else:
        merged.append((x1, x2))


# Normalize character for CNN
def prepare_character(character):

    h, w = character.shape

    scale = 20 / max(w, h)

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    resized = cv2.resize(
        character,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros((28, 28), dtype=np.uint8)

    x = (28 - new_w) // 2
    y = (28 - new_h) // 2

    canvas[y:y+new_h, x:x+new_w] = resized

    tensor = torch.from_numpy(canvas).float() / 255

    return tensor.unsqueeze(0).unsqueeze(0)


# Character prediction
def predict(character, model, classes):

    tensor = prepare_character(character)

    with torch.no_grad():

        probabilities = torch.softmax(
            model(tensor), dim=1
        )

        confidence, index = probabilities.max(dim=1)

    return classes[index.item()], confidence.item()


# Extract characters
characters = []

for x1, x2 in merged:

    region = clean[:, x1:x2]

    points = cv2.findNonZero(region)

    if points is None:
        continue

    x, y, w, h = cv2.boundingRect(points)

    character = region[y:y+h, x:x+w]

    if cv2.countNonZero(character) < 30:
        continue

    characters.append(
        (character, x1+x, y, w, h)
    )

print("Characters detected:", len(characters))


# First check for an equal sign using linear CNN
linear_predictions = [
    predict(char, linear_model, LINEAR_CLASSES)
    for char, x, y, w, h in characters
]

is_equation = any(
    symbol == "="
    for symbol, confidence in linear_predictions
)

# Select suitable model
if is_equation:
    model = linear_model
    classes = LINEAR_CLASSES
    print("Mode: Linear equation")

else:
    model = arithmetic_model
    classes = ARITHMETIC_CLASSES
    print("Mode: Arithmetic")


# Recognize expression
expression = ""

output = cv2.cvtColor(
    cv2.bitwise_not(clean),
    cv2.COLOR_GRAY2BGR
)

for character, x, y, w, h in characters:

    symbol, confidence = predict(
        character, model, classes
    )

    expression += symbol

    print(
        f"Recognized: {symbol} | "
        f"Confidence: {confidence*100:.2f}%"
    )

    cv2.rectangle(
        output,
        (x, y),
        (x+w, y+h),
        (0, 255, 0),
        2
    )

    cv2.putText(
        output,
        symbol,
        (x, max(15, y-10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )


print("\nRecognized Expression:", expression)


# Convert a linear expression into SymPy terms
def parse_linear_side(side, variable):

    pattern = r"[+-]?(?:\d*[A-Za-z]|\d+)"

    if not re.fullmatch(
        r"[+-]?(?:\d*[A-Za-z]|\d+)"
        r"(?:[+-](?:\d*[A-Za-z]|\d+))*",
        side
    ):
        raise ValueError("Invalid equation format")

    result = sp.Integer(0)

    for term in re.findall(pattern, side):

        if variable.name in term:

            coefficient = term[:-1]

            if coefficient in ("", "+"):
                coefficient = 1

            elif coefficient == "-":
                coefficient = -1

            else:
                coefficient = int(coefficient)

            result += coefficient * variable

        else:
            result += int(term)

    return result


# Symbolic reasoning
try:

    if "=" in expression:

        variables = set(
            re.findall(r"[A-Za-z]", expression)
        )

        if len(variables) != 1:
            raise ValueError(
                "Exactly one variable is required"
            )

        variable = sp.Symbol(next(iter(variables)))

        left, right = expression.split("=")

        lhs = parse_linear_side(left, variable)
        rhs = parse_linear_side(right, variable)

        difference = sp.expand(lhs - rhs)

        if difference == 0:

            answer = "Infinite solutions"

        else:

            solutions = sp.solve(
                difference, variable
            )

            if solutions:
                answer = f"{variable} = {solutions[0]}"
            else:
                answer = "No solution"

    else:

        if not re.fullmatch(
            r"[+-]?\d+(?:[+-]\d+)+",
            expression
        ):
            raise ValueError("Invalid arithmetic expression")

        terms = re.findall(
            r"[+-]?\d+", expression
        )

        answer = str(sum(int(t) for t in terms))

    print("Answer:", answer)

except Exception as error:

    answer = "Invalid expression"
    print("Error:", error)


# Display final result
result_image = cv2.copyMakeBorder(
    output,
    0, 90, 0, 0,
    cv2.BORDER_CONSTANT,
    value=(255, 255, 255)
)

cv2.putText(
    result_image,
    "Expression: " + expression,
    (15, output.shape[0] + 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 0, 0),
    2
)

cv2.putText(
    result_image,
    "Answer: " + answer,
    (15, output.shape[0] + 65),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 150, 0),
    2
)

cv2.imshow("Neuro-Symbolic AI Solver", result_image)

cv2.waitKey(0)
cv2.destroyAllWindows()