import torch
import torch.nn as nn

from p2 import CustomImageDataset

class AlexNetCaltech(nn.Module):
    def __init__(self, num_classes=101):
        super().__init__()
        # Bagian ekstraksi fitur (konvolusi dan pooling)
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
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        
        # Bagian klasifikasi (lapisan fully connected)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            # Dropout digunakan untuk mencegah overfitting
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        # Alur maju data melalui jaringan
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1) # Ratakan tensor menjadi vektor
        x = self.classifier(x)
        return x
#p6 scrip pelatitihan
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import transforms,models
from sklearn.metrics import classification_report
from PIL import Image

# Pastikan import ini sesuai dengan struktur folder Anda
# from models.alexnet import AlexNetCaltech
# from utils.datasets import CustomImageDataset

# Gunakan GPU jika tersedia, jika tidak gunakan CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

images= "sampel_hewan" # Sesuaikan dengan jalur folder Anda
BATCH_SIZE = 16
LR = 5e-5
EPOCHS = 10
# 1. Persiapkan transformasi gambar
data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 2. Muat seluruh dataset (Asumsi kelas CustomImageDataset sudah didefinisikan)
full_dataset = CustomImageDataset(sampel_hewan=images, transform=data_transforms)
# 3. Bagi dataset: 80% untuk latihan, 20% untuk validasi
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_set, val_set = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
#4. Inisialisasi model, fungsi loss, dan optimizer
num_classes = len(full_dataset.classes)
model = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)
num_ftrs = model.classifier[6].in_features
model.classifier[6] = nn.Linear(num_ftrs, num_classes)
model = model.to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
# 5. Mulai proses pelatihan
# --- BAGIAN TRAINING LOOP (PASTIKAN INDENTASINYA SEPERTI INI) ---

print(f"🚀 Mulai pelatihan pada: {DEVICE}")

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    
    # Loop Training (Masuk 1 level)
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * imgs.size(0)
    
    avg_loss = running_loss / len(train_loader.dataset)

    # --- TAHAP VALIDASI (Masih di dalam 'for epoch', sejajar dengan model.train) ---
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = model(imgs)
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
    
    acc = correct / total if total > 0 else 0
    
    # --- BARIS PRINT (PENTING: Harus sejajar dengan model.eval agar muncul tiap epoch) ---
    print(f"Epoch {epoch+1:2d}/{EPOCHS} - Loss: {avg_loss:.4f}, Akurasi Val: {acc:.4f}")