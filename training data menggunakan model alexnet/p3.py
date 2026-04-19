import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

# 1. Transformasi: ubah ukuran, jadikan tensor, lalu normalisasi
transform = T.Compose([
    T.Resize((224, 224)),      # Ubah ukuran gambar menjadi 224x224
    T.ToTensor(),              # Ubah gambar menjadi tensor PyTorch (0-1)
    T.Normalize(               # Normalisasi per saluran warna (RGB)
        mean=[0.485, 0.456, 0.406], 
        std=[0.229, 0.224, 0.225]
    )
])

# 2. Unduh dan muat dataset CIFAR-10
# train=True untuk data latih, train=False untuk data uji
train_ds = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=True, transform=transform
)
test_ds = torchvision.datasets.CIFAR10(
    root="./data", train=False, download=True, transform=transform
)

# 3. Buat DataLoader untuk pelatihan dan pengujian
# Batch size menentukan berapa banyak gambar yang diproses sekaligus
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)
@torch.no_grad() # Menonaktifkan perhitungan gradien untuk menghemat memori
def evaluate(model, loader, device):
    model.eval() # Mengatur model ke mode evaluasi (mematikan Dropout/Batchnorm)
    
    correct, total = 0, 0
    
    for xb, yb in loader:
        # Pindahkan data ke perangkat (CPU atau GPU)
        xb, yb = xb.to(device), yb.to(device)
        
        # 1. Maju (Forward): Hitung prediksi model
        logits = model(xb) 
        
        # 2. Ambil indeks kelas dengan skor tertinggi (prediksi)
        _, preds = torch.max(logits, 1) 
        
        # 3. Hitung total prediksi yang benar
        correct += (preds == yb).sum().item()
        total += yb.size(0)
        
    # 4. Hitung Akurasi (Jumlah benar dibagi total data)
    acc = correct / total 
    return acc
# --- Tambahkan di paling bawah p3.py ---

if __name__ == "__main__":
    print("\n" + "="*30)
    print("PENGECEKAN DATASET CIFAR-10")
    print("="*30)
    print(f"Jumlah Data Latih: {len(train_ds)}")
    print(f"Jumlah Data Uji  : {len(test_ds)}")
    
    # Ambil satu contoh data dari loader
    images, labels = next(iter(train_loader))
    print(f"Ukuran Batch Gambar: {images.shape}") # Harusnya [64, 3, 224, 224]
    print(f"Ukuran Batch Label : {labels.shape}")
    print("="*30)
    print("✅ Dataset siap digunakan untuk training!")