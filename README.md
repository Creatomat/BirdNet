# BirdNet

BirdNet is a PyTorch image classification project that uses transfer learning with **ResNet-18** to classify images into three categories: **Birds**, **Flowers**, and **other**.

---

## Project Structure

```text
BirdNet/
├── BirdNet_train.py     Trains the ResNet-18 classifier on dataset/train and saves BirdNet.pth
├── BirdNet_inf.py       Loads BirdNet.pth and evaluates accuracy on dataset/test
├── tester.py            Verifies CUDA availability and prints the active GPU name
|
├── BirdNet.pth          Trained PyTorch model (~44.8 MB) used/produced by the root scripts
├── models/
│   └── BirdNet.pth      Archived/alternate trained model checkpoint (~44.8 MB)
├── dataset/
│   ├── train/           Training images grouped by class (Place training data here)
│   └── test/            Evaluation images grouped by class (Place testing data here)
└── BirdEnv/             Python 3.14 (PyTorch + CUDA 13.0, torchvision, Pillow)
```

---

## How It Works

### 1. Model Architecture

- Uses `torchvision.models.resnet18` initialized with default ImageNet pretrained weights (`ResNet18_Weights.DEFAULT`).
- Replaces the final fully connected classification head (`model.fc`) with a linear layer outputting **3 logits** corresponding to the 3 dataset classes (`Birds`, `Flowers`, `other`).

### 2. Data Loading & Preprocessing

- Both training and evaluation use `torchvision.datasets.ImageFolder`, which automatically assigns numeric labels to subdirectories in alphabetical order:
  - `0`: `Birds`
  - `1`: `Flowers`
  - `2`: `other`

---

## Prerequisites

- Python 3.x with:
  - `torch` (with CUDA support recommended for training)
  - `torchvision`
  - `pillow`
- An NVIDIA GPU with CUDA drivers (Running on cpu possible but not intended)

---

## How to Use

### Prepare Your Dataset

Organize images into class folders under `dataset/train/` and `dataset/test/`:

```text
dataset/
├── train/
│   ├── Birds/
│   ├── Flowers/
│   └── other/
└── test/
    ├── Birds/
    ├── Flowers/
    └── other/
```

- If you add or remove classes, update the output size (`3`) in `model.fc = nn.Linear(model.fc.in_features, 3)` in `BirdNet_train.py`.

### 3. Train the Model

Run the training script from the project root:

```powershell
python BirdNet_train.py
```

- Adjust `BATCH_SIZE`, `EPOCHS`, `LR`, or `num_workers` directly at the top/DataLoader section of `BirdNet_train.py` to match your hardware.

# 
