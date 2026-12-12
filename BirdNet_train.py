import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from torchvision.models import ResNet18_Weights

# Configuration for hardware

BATCH_SIZE = 64
EPOCHS = 30
LR = 0.0001
device = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    print("Using device:", device)

    # Image transformation and then loading for training

    train_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_data = datasets.ImageFolder("dataset/train", transform=train_transform)
    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=16, #cpu threads
        pin_memory=True #reserve vram
    )

    print("The following classes have been loaded:", train_data.classes)

    # Model construction on top of resnet18

    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    #Replace last layer of model with own dataset
    model.fc = nn.Linear(model.fc.in_features, 3) #3 is number of datatypes
    model = model.to(device) #load model to hardware

    # Optimization and precision control

    criterion = nn.CrossEntropyLoss() #Informs model of entropy
    optimizer = optim.Adam(model.parameters(), lr=LR) #updates model with ADAM optimizer
    scaler = GradScaler() #mixed precision during training

    # Trainer

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad() #start from zero gradation

            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward() #punish when loss
            scaler.step(optimizer) #reward according to optimizer above
            scaler.update() #apply changes

            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {running_loss:.4f}") #report losses per epoch

    # Save model and exit

    torch.save(model, "BirdNet.pth")
    print("BirdNet Trained")

# fix for numworkers

if __name__ == '__main__':
    main()
