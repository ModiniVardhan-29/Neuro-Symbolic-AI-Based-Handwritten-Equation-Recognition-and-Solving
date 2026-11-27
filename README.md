
# Neuro-Symbolic AI-Based Handwritten Equation Solver

## Project Overview

An intelligent handwritten mathematical equation recognition and solving system that integrates Deep Learning, Computer Vision, and Symbolic AI.

The system captures handwritten mathematical expressions through a webcam, recognizes individual characters using custom Convolutional Neural Networks (CNNs), validates mathematical expressions using symbolic grammar, and generates solutions using SymPy.

## Problem Statement

Conventional handwriting recognition systems often struggle with visually similar characters and lack mathematical contextual understanding.

This project addresses these challenges by combining neural network-based character recognition with rule-based mathematical reasoning.

## Key Features

- Webcam-based handwritten equation acquisition
- Image preprocessing and shadow removal
- Automatic character segmentation
- Custom dual-CNN architecture
- Multi-digit arithmetic recognition
- Single-variable linear equation solving
- Neural prediction probability fusion
- Grammar-constrained beam search
- Symbolic mathematical expression validation
- Manual confirmation for uncertain predictions
- Algebraic reasoning using SymPy

## System Architecture

```mermaid
flowchart TD
    A[Handwritten Mathematical Equation] --> B[Webcam Image Acquisition]
    B --> C[Image Preprocessing]
    C --> D[Character Segmentation]
    D --> E[28x28 Character Normalization]
    E --> F[Arithmetic CNN - 12 Classes]
    E --> G[Linear Equation CNN - 65 Classes]
    F --> H[Prediction Probability Fusion]
    G --> H
    H --> I[Symbolic Grammar Validation]
    I --> J[Expression Confirmation]
    J --> K[SymPy Symbolic Reasoning]
    K --> L[Final Mathematical Solution]
```

## CNN Architecture

The project implements two custom CNN models using PyTorch.

### Model 1: Arithmetic CNN

Designed to recognize handwritten digits and basic arithmetic operators.

| Layer | Configuration |
|---|---|
| Input | 1 x 28 x 28 |
| Convolution 1 | 32 filters, 3 x 3 |
| Activation | ReLU |
| Max Pooling | 2 x 2 |
| Convolution 2 | 64 filters, 3 x 3 |
| Activation | ReLU |
| Max Pooling | 2 x 2 |
| Flatten | 3136 features |
| Fully Connected | 128 neurons |
| Activation | ReLU |
| Dropout | 0.2 |
| Output | 12 classes |

### Model 2: Linear Equation CNN

Designed to recognize handwritten digits, uppercase and lowercase English alphabets, and mathematical operators.

| Layer | Configuration |
|---|---|
| Input | 1 x 28 x 28 |
| Convolution 1 | 32 filters, 3 x 3 |
| Activation | ReLU |
| Max Pooling | 2 x 2 |
| Convolution 2 | 64 filters, 3 x 3 |
| Activation | ReLU |
| Max Pooling | 2 x 2 |
| Convolution 3 | 128 filters, 3 x 3 |
| Activation | ReLU |
| Flatten | 6272 features |
| Fully Connected | 256 neurons |
| Activation | ReLU |
| Dropout | 0.3 |
| Output | 65 classes |

## Datasets

- MNIST: Handwritten digit recognition.
- EMNIST ByClass: Handwritten digit and alphabet recognition.
- Synthetic Dataset: Addition, subtraction, and equality symbol recognition.

## Data Augmentation

The following augmentation techniques were applied to improve robustness against handwriting variations:

- Random rotation
- Translation
- Scaling
- Shearing
- Stroke thickness variation
- Character centering and normalization

## Model Performance

| Model | Classes | Test Accuracy |
|---|---:|---:|
| Arithmetic CNN | 12 | 99.21% |
| Original Linear CNN | 65 | 79.36% |
| Fine-tuned Linear CNN | 65 | 79.09% |

### Fine-Tuned CNN Training Configuration

| Parameter | Value |
|---|---|
| Training Samples | 135,936 |
| Validation Samples | 33,532 |
| Testing Samples | 27,348 |
| Epochs | 15 |
| Optimizer | AdamW |
| Learning Rate | 0.0003 |
| Weight Decay | 0.0001 |
| Loss Function | Cross-Entropy Loss |
| Scheduler | ReduceLROnPlateau |

**Note:** The reported accuracies represent individual character classification rather than complete equation recognition. The original and fine-tuned models use different evaluation configurations.

## Neuro-Symbolic AI Approach

The project integrates two complementary AI approaches.

### Neural Intelligence

- CNN-based feature extraction
- Handwritten character classification
- Character probability estimation
- Data-driven pattern recognition

### Symbolic Intelligence

- Mathematical grammar validation
- Rule-based expression correction
- Grammar-constrained candidate selection
- Single-variable constraints
- Algebraic equation solving

The symbolic component evaluates alternative character predictions using mathematical constraints to address ambiguous neural predictions.

For example:

- Handwritten input: 2x + 6 = 24
- Ambiguous CNN prediction: zx + 6 = 24
- Valid candidate: 2x + 6 = 24
- Symbolic solution: x = 9

## Supported Mathematical Expressions

| Expression | Expected Solution |
|---|---|
| 5 + 5 | 10 |
| 25 + 13 | 38 |
| 5 + 6 - 3 | 8 |
| 2x + 6 = 24 | x = 9 |
| 3y + 6 = 12 | y = 2 |
| 6k - 6 = 24 | k = 5 |
| 2x + 4 = x + 9 | x = 5 |

These examples illustrate the intended mathematical capabilities. Automatic recognition accuracy may vary depending on handwriting and image quality.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core development |
| PyTorch | Deep learning and CNN training |
| OpenCV | Computer vision and image preprocessing |
| NumPy | Numerical operations |
| Pillow | Image processing |
| SymPy | Symbolic mathematical reasoning |
| Regular Expressions | Mathematical grammar validation |
| Beam Search | Candidate expression selection |

## Installation

Clone the repository:

```bash
git clone https://github.com/ModiniVardhan-29/Neuro-Symbolic-AI-Equation-Solver.git
cd Neuro-Symbolic-AI-Equation-Solver
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

### 1. Capture a handwritten equation

```bash
python camera.py
```

Press C to capture the equation and Q to exit.

### 2. Preprocess the captured image

```bash
python preprocess.py
```

### 3. Run the arithmetic solver

```bash
python simpler_solver.py
```

### 4. Run the linear equation solver

```bash
python linear_solver.py
```

## Trained Models

- arithmetic_cnn.pth
- linear_cnn.pth
- linear_cnn_v3.pth

## Applications

- AI-powered mathematical calculators
- Intelligent educational systems
- Handwritten document digitization
- Mathematical learning assistants
- Automated academic assessment

## Current Limitations

- Recognition errors between visually similar characters.
- Sensitivity to webcam lighting and shadows.
- Incorrect segmentation of disconnected handwritten strokes.
- Limited generalization to unseen handwriting styles.
- End-to-end equation recognition accuracy is yet to be formally evaluated.

## Future Enhancements

- Improved character segmentation and recognition
- Real-time mathematical expression recognition
- Multiplication and division support
- Quadratic and simultaneous equation solving
- Fraction and exponent recognition
- Interactive graphical user interface
- End-to-end performance benchmarking

## Project Status

Under active development.

The core CNN models and symbolic mathematical solver have been implemented. Current development focuses on improving webcam-based recognition, character segmentation, and automatic expression correction.

## Author

**Prasadam Modini Vardhan**

B.Tech - Artificial Intelligence and Data Science

- [GitHub](https://github.com/ModiniVardhan-29)
- [LinkedIn](https://www.linkedin.com/in/p-modini-vardhan-338a53394/)
