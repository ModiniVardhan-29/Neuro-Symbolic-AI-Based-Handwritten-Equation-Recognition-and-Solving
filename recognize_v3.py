import cv2
import numpy as np
import torch
import torch.nn as nn
import sympy as sp
import re
import math


# ==========================================
# 1. CHARACTER CLASSES
# ==========================================

ARITHMETIC_CLASSES = "0123456789-+"

LINEAR_CLASSES = (
    "0123456789"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "-+="
)


# ==========================================
# 2. CNN ARCHITECTURES
# ==========================================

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


# ==========================================
# 3. LOAD TRAINED MODELS
# ==========================================

arithmetic_model = ArithmeticCNN()
linear_model = LinearCNN()

arithmetic_model.load_state_dict(
    torch.load(
        "arithmetic_cnn.pth",
        map_location="cpu",
        weights_only=True
    )
)

linear_model.load_state_dict(
    torch.load(
        "linear_cnn.pth",
        map_location="cpu",
        weights_only=True
    )
)

arithmetic_model.eval()
linear_model.eval()

print("Both CNN models loaded successfully!")


# ==========================================
# 4. LOAD PROCESSED IMAGE
# ==========================================

image = cv2.imread("processed.png", 0)

if image is None:
    print("Processed image not found.")
    exit()

_, binary = cv2.threshold(
    image, 127, 255, cv2.THRESH_BINARY_INV
)

height, width = binary.shape


# ==========================================
# 5. REMOVE BACKGROUND NOISE
# ==========================================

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


# ==========================================
# 6. CHARACTER SEGMENTATION
# ==========================================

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

if not characters:
    print("No characters detected.")
    exit()


# ==========================================
# 7. IMPROVED CHARACTER NORMALIZATION
# ==========================================

def prepare_character(character):

    # Remove unnecessary empty space

    points = cv2.findNonZero(character)

    if points is not None:

        x, y, w, h = cv2.boundingRect(points)

        character = character[y:y+h, x:x+w]

    h, w = character.shape

    # Preserve aspect ratio

    scale = 20.0 / max(h, w)

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    resized = cv2.resize(
        character,
        (new_w, new_h),
        interpolation=cv2.INTER_LINEAR
    )

    # Create a 28x28 canvas

    canvas = np.zeros((28, 28), dtype=np.uint8)

    x = (28 - new_w) // 2
    y = (28 - new_h) // 2

    canvas[y:y+new_h, x:x+new_w] = resized

    # Calculate center of mass

    moments = cv2.moments(canvas)

    if moments["m00"] != 0:

        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        shift_x = 13.5 - cx
        shift_y = 13.5 - cy

        matrix = np.float32([
            [1, 0, shift_x],
            [0, 1, shift_y]
        ])

        canvas = cv2.warpAffine(
            canvas,
            matrix,
            (28, 28)
        )

    # Convert image to CNN tensor

    tensor = torch.from_numpy(canvas).float() / 255.0

    return tensor.unsqueeze(0).unsqueeze(0)


# ==========================================
# 8. DUAL CNN CHARACTER PREDICTION
# ==========================================

def get_candidates(character):

    tensor = prepare_character(character)

    with torch.no_grad():

        arithmetic_probs = torch.softmax(
            arithmetic_model(tensor),
            dim=1
        )[0]

        linear_probs = torch.softmax(
            linear_model(tensor),
            dim=1
        )[0]

    arithmetic_scores = {
        symbol: arithmetic_probs[i].item()
        for i, symbol in enumerate(ARITHMETIC_CLASSES)
    }

    linear_scores = {
        symbol: linear_probs[i].item()
        for i, symbol in enumerate(LINEAR_CLASSES)
    }

    shared_mass = sum(
        linear_scores[s]
        for s in ARITHMETIC_CLASSES
    )

    combined = linear_scores.copy()

    for symbol in ARITHMETIC_CLASSES:

        combined[symbol] = (
            0.4 * linear_scores[symbol]
            + 0.6 * shared_mass
            * arithmetic_scores[symbol]
        )

    # Best digit predictions

    digits = sorted(
        [(s, combined[s]) for s in "0123456789"],
        key=lambda item: item[1],
        reverse=True
    )[:3]

    # Best letter predictions

    letters = sorted(
        [(s, combined[s])
         for s in LINEAR_CLASSES if s.isalpha()],
        key=lambda item: item[1],
        reverse=True
    )[:3]

    # Mathematical operators

    operators = [
        (s, combined[s]) for s in "-+="
    ]

    candidates = digits + letters + operators

    candidates.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return candidates, arithmetic_scores


# ==========================================
# 9. MATHEMATICAL GRAMMAR
# ==========================================

TERM = r"(?:\d*[A-Za-z]|\d+)"

SIDE = rf"[+-]?{TERM}(?:[+-]{TERM})*"

ARITHMETIC_PATTERN = r"[+-]?\d+(?:[+-]\d+)+"


def valid_expression(expression):

    if re.fullmatch(
        ARITHMETIC_PATTERN, expression
    ):
        return True

    if expression.count("=") != 1:
        return False

    left, right = expression.split("=")

    variables = set(
        re.findall(r"[A-Za-z]", expression)
    )

    if len(variables) != 1:
        return False

    return bool(
        re.fullmatch(SIDE, left)
        and re.fullmatch(SIDE, right)
    )


def valid_prefix(expression):

    if expression.count("=") > 1:
        return False

    variables = set(
        re.findall(r"[A-Za-z]", expression)
    )

    if len(variables) > 1:
        return False

    if expression.startswith("="):
        return False

    if re.search(
        r"[A-Za-z][A-Za-z0-9]", expression
    ):
        return False

    if re.search(r"[+-][+-=]", expression):
        return False

    return True


# ==========================================
# 10. COLLECT CHARACTER PREDICTIONS
# ==========================================

all_candidates = []
arithmetic_candidates = []
equal_probabilities = []

print("\nCharacter predictions:")

for i, (character, x, y, w, h) in enumerate(characters):

    candidates, arithmetic_scores = get_candidates(
        character
    )

    all_candidates.append(candidates)

    arithmetic_candidates.append(
        sorted(
            arithmetic_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )[:5]
    )

    equal_probabilities.append(
        dict(candidates)["="]
    )

    print(
        f"Character {i+1}:",
        [(s, round(p * 100, 2))
         for s, p in candidates[:5]]
    )


# ==========================================
# 11. GRAMMAR-CONSTRAINED BEAM SEARCH
# ==========================================

def beam_search(candidate_list, equation_mode):

    beam = [("", 0.0)]

    for candidates in candidate_list:

        new_beam = []

        for prefix, score in beam:

            for symbol, probability in candidates:

                expression = prefix + symbol

                if not valid_prefix(expression):
                    continue

                new_score = score + math.log(
                    max(probability, 1e-10)
                )

                new_beam.append(
                    (expression, new_score)
                )

        new_beam.sort(
            key=lambda item: item[1],
            reverse=True
        )

        beam = new_beam[:3000]

        if not beam:
            break

    valid_results = []

    for expression, score in beam:

        if not valid_expression(expression):
            continue

        if equation_mode and "=" not in expression:
            continue

        if not equation_mode and "=" in expression:
            continue

        valid_results.append(
            (expression, score)
        )

    return sorted(
        valid_results,
        key=lambda item: item[1],
        reverse=True
    )


# ==========================================
# 12. SELECT EXPRESSION TYPE
# ==========================================

equal_score = max(equal_probabilities)

print(f"\nEqual sign score: {equal_score:.3f}")

if equal_score >= 0.50:

    mode = "Linear Equation"

    valid_results = beam_search(
        all_candidates,
        equation_mode=True
    )

elif equal_score <= 0.10:

    mode = "Arithmetic"

    valid_results = beam_search(
        arithmetic_candidates,
        equation_mode=False
    )

else:

    print("\nExpression type is uncertain.")
    print("1. Addition/Subtraction")
    print("2. Linear Equation")

    choice = input(
        "Select expression type: "
    ).strip()

    if choice == "1":

        mode = "Arithmetic"

        valid_results = beam_search(
            arithmetic_candidates,
            equation_mode=False
        )

    elif choice == "2":

        mode = "Linear Equation"

        valid_results = beam_search(
            all_candidates,
            equation_mode=True
        )

    else:

        mode = "Unknown"
        valid_results = []

print("Mode:", mode)


# ==========================================
# 13. SYMBOLIC EXPRESSION PARSER
# ==========================================

def parse_side(side, variable):

    if not re.fullmatch(SIDE, side):
        raise ValueError("Invalid equation format")

    result = sp.Integer(0)

    terms = re.findall(
        r"[+-]?(?:\d*[A-Za-z]|\d+)",
        side
    )

    for term in terms:

        if term[-1].isalpha():

            if term[-1] != variable.name:
                raise ValueError("Multiple variables")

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


# ==========================================
# 14. SYMBOLIC REASONING
# ==========================================

def solve_expression(expression):

    if not valid_expression(expression):
        raise ValueError("Invalid expression")

    # Addition and subtraction

    if "=" not in expression:

        terms = re.findall(
            r"[+-]?\d+", expression
        )

        return str(
            sum(int(term) for term in terms)
        )

    # Automatically identify variable

    variable_name = re.findall(
        r"[A-Za-z]", expression
    )[0]

    variable = sp.Symbol(variable_name)

    left, right = expression.split("=")

    lhs = parse_side(left, variable)
    rhs = parse_side(right, variable)

    difference = sp.expand(lhs - rhs)

    if difference == 0:
        return "Infinite solutions"

    solutions = sp.solve(
        difference, variable
    )

    if not solutions:
        return "No solution"

    return f"{variable} = {solutions[0]}"


# ==========================================
# 15. SELECT BEST EXPRESSION
# ==========================================

expression = ""
answer = "Unable to recognize"
uncertain = False

if valid_results:

    print("\nPossible expressions:")

    for candidate, score in valid_results[:5]:

        print(
            candidate,
            "| Score:",
            round(score, 3)
        )

    expression = valid_results[0][0]

    # Detect ambiguous expressions

    if len(valid_results) > 1:

        score_difference = (
            valid_results[0][1]
            - valid_results[1][1]
        )

        if score_difference < 1.0:
            uncertain = True

    selected_candidates = (
        arithmetic_candidates
        if mode == "Arithmetic"
        else all_candidates
    )

    # Detect weak character predictions

    for symbol, candidates in zip(
        expression, selected_candidates
    ):

        if dict(candidates).get(symbol, 0) < 0.10:
            uncertain = True

    if uncertain:

        print("\nRecognition is uncertain.")
        print("Verify the expression before solving.")

        options = valid_results[:5]

        for i, (candidate, score) in enumerate(options):

            print(f"{i+1}. {candidate}")

        choice = input(
            "Select correct expression or 0 to retry: "
        ).strip()

        if choice.isdigit() and (
            1 <= int(choice) <= len(options)
        ):

            expression = options[int(choice)-1][0]

            answer = solve_expression(expression)

        else:

            answer = "Capture again"

    else:

        answer = solve_expression(expression)


print("\nRecognized Expression:", expression)
print("Answer:", answer)


# ==========================================
# 16. DISPLAY RECOGNIZED CHARACTERS
# ==========================================

output = cv2.cvtColor(
    cv2.bitwise_not(clean),
    cv2.COLOR_GRAY2BGR
)

for i, (character, x, y, w, h) in enumerate(characters):

    cv2.rectangle(
        output,
        (x, y),
        (x+w, y+h),
        (0, 255, 0),
        2
    )

    if i < len(expression):

        cv2.putText(
            output,
            expression[i],
            (x, max(15, y-10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )


# ==========================================
# 17. DISPLAY FINAL RESULT
# ==========================================

result_image = cv2.copyMakeBorder(
    output,
    0, 130,
    0, max(0, 750-output.shape[1]),
    cv2.BORDER_CONSTANT,
    value=(255, 255, 255)
)

cv2.putText(
    result_image,
    "Mode: " + mode,
    (15, output.shape[0] + 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 0, 0),
    2
)

cv2.putText(
    result_image,
    "Expression: " + expression,
    (15, output.shape[0] + 65),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 0, 0),
    2
)

answer_color = (
    (0, 0, 255)
    if answer in ("Capture again", "Unable to recognize")
    else (0, 150, 0)
)

cv2.putText(
    result_image,
    "Answer: " + answer,
    (15, output.shape[0] + 105),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    answer_color,
    2
)

cv2.imshow(
    "Neuro-Symbolic AI Solver V3",
    result_image
)

cv2.waitKey(0)
cv2.destroyAllWindows()