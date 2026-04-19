import os
from PIL import Image
from torch.utils.data import Dataset

class CustomImageDataset(Dataset):
    def __init__(self, caltech101, transform=None):
        """
        Struktur folder yang diharapkan:
        root_dir/
            kelas_a/
                gambar001.jpg
            kelas_b/
                gambarXYZ.jpg
        """
        self.caltech101 = caltech101
        self.transform = transform
        
        # 1. Ambil semua nama subfolder sebagai nama kelas (label)
        self.classes = sorted([
            d for d in os.listdir(caltech101) 
            if os.path.isdir(os.path.join(caltech101, d))
        ])
        
        # 2. Buat pemetaan: nama_kelas -> angka_indeks (misal: 'cat' -> 0)
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        
        # 3. Kumpulkan semua jalur (path) gambar dan labelnya
        self.image_paths = []
        for cls in self.classes:
            cls_folder = os.path.join(caltech101, cls)
            for fname in os.listdir(cls_folder):
                # Hanya mengambil file dengan ekstensi gambar yang didukung
                if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                    path = os.path.join(cls_folder, fname)
                    self.image_paths.append((path, self.class_to_idx[cls]))

    def __len__(self):
        """Mengembalikan total jumlah gambar dalam dataset"""
        return len(self.image_paths)

    def __getitem__(self, idx):
        """Mengambil satu gambar dan label berdasarkan indeks"""
        path, label = self.image_paths[idx]
        
        # Buka gambar dan pastikan formatnya RGB
        image = Image.open(path).convert("RGB")
        
        # Terapkan transformasi (Resize, ToTensor, Normalize, dll) jika ada
        if self.transform:
            image = self.transform(image)
            
        return image, label
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

# 1. Definisi Transformasi: Mengubah ukuran, format, dan normalisasi
transform = T.Compose([
    T.Resize((224, 224)),           # Mengubah ukuran gambar menjadi 224x224 piksel [cite: 598-600]
    T.ToTensor(),                   # Mengubah gambar menjadi format Tensor PyTorch [cite: 602-604]
    T.Normalize(                    # Normalisasi nilai piksel berdasarkan standar ImageNet [cite: 605-607]
        mean=[0.485, 0.456, 0.406], 
        std=[0.229, 0.224, 0.225]
    )
])

# 2. Unduh dan Muat Dataset CIFAR-10
# Dataset pelatihan (Train) [cite: 618-620]
train_ds = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=True, transform=transform
)
# Dataset pengujian (Test) [cite: 621-622]
test_ds = torchvision.datasets.CIFAR10(
    root="./data", train=False, download=True, transform=transform
)

# 3. Buat DataLoader untuk mengelola Batch Data
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)# [cite: 624]
test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)# [cite: 630]
import torch

@torch.no_grad() # Menonaktifkan penghitungan gradien untuk menghemat memori [cite: 634]
def evaluate(model, loader, device):
    """Fungsi untuk menghitung akurasi model pada dataset tertentu"""
    model.eval() # Mengatur model ke mode evaluasi (mematikan Dropout/Batch Norm) [cite: 637-639]
    correct, total = 0, 0
    
    for xb, yb in loader:
        # Pindahkan data ke perangkat yang digunakan (CPU/GPU) [cite: 645]
        xb, yb = xb.to(device), yb.to(device)
        
        # Hitung prediksi model [cite: 645]
        logits = model(xb)
        
        # Ambil indeks kelas dengan skor (logit) tertinggi [cite: 648-649]
        _, preds = torch.max(logits, 1)
        
        # Hitung jumlah prediksi yang benar [cite: 650-652]
        correct += (preds == yb).sum().item()
        total += yb.size(0)# [cite: 658-659]

    # Hitung akurasi akhir: (jumlah benar / total data) [cite: 660-662]
    acc = correct / total
    return acc