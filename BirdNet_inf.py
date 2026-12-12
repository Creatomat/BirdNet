import os
import shutil
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from torchvision.models import ResNet18_Weights

# Configuration for hardware

BATCH_SIZE = 64
input_dir = "dataset/unsorted"
output_dir = "dataset/sorted"
class_names = ["Birds", "Flowers", "other"]
device = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    print("Using device:", device)

    # Image transformation and then loading for training

    inf_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    inf_data = datasets.ImageFolder("dataset/test", transform=inf_transform)
    inf_loader = DataLoader(
        inf_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4, #cpu threads
        pin_memory=True #reserve vram
    )

    print("The following classes have been detected:", inf_data.classes)

    model = torch.load("BirdNet.pth", weights_only=False)
    model = model.to(device) #load model to hardware

    model.eval() #set model to evaluation mode

    total_predictions = 0
    correct_predictions = 0 
    
    with torch.no_grad():
        for images, labels in inf_loader:
            images = images.to(device)
            labels = labels.to(device)

            # Get predictions
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            # Tally score
            total_predictions += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()

    # Calculate and print final accuracy
    if total_predictions > 0:
        accuracy = (correct_predictions / total_predictions) * 100
        print(f"\nFinal Accuracy: {accuracy:.2f}% ({correct_predictions}/{total_predictions})")
    else:
        print("\nNo images found in the test folder!")

# fix for numworkers

if __name__ == '__main__':
    main()