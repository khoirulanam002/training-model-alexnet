import warnings
warnings.filterwarnings("ignore")

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms 
from sklearn.metrics import confusion_matrix
import torch
import torch.nn as nn

from p2 import CustomImageDataset

class AlexNetCaltech(nn.Module):
    def __init__(self, num_classes=101):
        super(AlexNetCaltech, self).__init__()
        
        # 1. Bagian Ekstraksi Fitur (Konvolusi dan Pooling)
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        
        # 2. Penyeragaman ukuran output menjadi 6x6
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        
        # 3. Bagian Klasifikasi (Fully Connected Layers)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5), # Mencegah overfitting
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        # Alur maju data melalui jaringan
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1) # Meratakan tensor menjadi vektor 1D
        x = self.classifier(x)
        return x
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms,models

# Import model kustom
# Pastikan file model dan dataset berada di folder yang benar
# from models.alexnet import AlexNetCaltech
# from utils.datasets import CustomImageDataset

# --- Konfigurasi ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
images= "caltech101"
BATCH_SIZE = 32
LR = 1e-4
EPOCHS = 10

# 1. Persiapkan Transformasi Gambar (Normalisasi standar ImageNet)
data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406], 
        std=[0.229, 0.224, 0.225]
    )
])

# 2. Muat dan Bagi Dataset (80% Latih, 20% Validasi)
full_dataset = CustomImageDataset(caltech101=images, transform=data_transforms)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_set, val_set = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

# 3. Inisialisasi Model, Loss, dan Optimizer
model = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)
# Ganti lapisan klasifikasi dengan jumlah kelas yang sesuai
num_ftrs = model.classifier[6].in_features
model.classifier[6] = nn.Linear(num_ftrs, len(full_dataset.classes))

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

# 4. Loop Pelatihan Utama
print(f"Memulai pelatihan pada: {DEVICE}")

for epoch in range(EPOCHS):
    # --- Tahap Pelatihan ---
    model.train()
    running_loss = 0.0
    
    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        
        # Alur Backward: Reset gradien -> Hitung Loss -> Backprop -> Update
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
    
    avg_loss = running_loss / len(train_loader.dataset)

    # --- Tahap Validasi (Tanpa menghitung gradien) ---
    all_preds = []
    all_labels = []
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            total += labels.size(0)
            correct += (preds == labels).sum().item()

    acc = correct / total
    scheduler.step()
    cm = confusion_matrix(all_labels, all_preds)
    print(f"Epoch {epoch+1:2d}/{EPOCHS} | Loss: {avg_loss:.4f} | Akurasi Val: {acc:.4f}") 
#yang sudah diupdate'