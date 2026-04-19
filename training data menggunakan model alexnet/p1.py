import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Pengaturan perangkat (GPU jika tersedia)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Buat dataset sederhana (misal: titik 2D dalam 2 kelas)
N = 500
X = torch.randn(N, 2)
# Label 1 jika x*y > 0 (kuadran 1 & 3), selainnya 0 (kuadran 2 & 4)
y = (X[:, 0] * X[:, 1] > 0).long() 

# Normalisasi data (mean=0, std=1)
mean = X.mean(dim=0, keepdim=True)
std = X.std(dim=0, keepdim=True) + 1e-8
X_norm = (X - mean) / std

dataset = TensorDataset(X_norm, y)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# 2. Definisikan Model MLP: input_dim=2, hidden_dim=16, num_classes=2
class SimpleMLP(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=16, num_classes=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        # Perhitungan maju (forward propagation)
        h = self.act(self.fc1(x))
        out = self.fc2(h)
        return out

model = SimpleMLP().to(device)

# Loss Function dan Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

# 3. Putaran pelatihan (training loop)
for epoch in range(50):
    model.train()
    total_loss = 0.0
    correct, total = 0, 0

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)

        # Maju (Forward)
        logits = model(xb)
        loss = criterion(logits, yb)

        # Mundur (Backward)
        optimizer.zero_grad()
        loss.backward()

        # Perbarui bobot (Update)
        optimizer.step()

        # Statistik
        total_loss += loss.item() * xb.size(0)
        _, preds = torch.max(logits, 1)
        correct += (preds == yb).sum().item()
        total += yb.size(0)

    avg_loss = total_loss / total
    acc = correct / total
    print(f"Epoch {epoch+1:2d} | Loss: {avg_loss:.4f} | Akurasi: {acc:.4f}")