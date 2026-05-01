# Case 7 — Bug: Adam replaced with vanilla SGD using same lr (slow convergence)
# Original: optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# Changed:  optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(root='data', train=True,  transform=transform, download=True)
test_dataset  = datasets.MNIST(root='data', train=False, transform=transform, download=True)
train_loader  = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader   = DataLoader(test_dataset,  batch_size=1000)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 10)
        )
    def forward(self, x):
        return self.net(x)

model     = MLP()
criterion = nn.CrossEntropyLoss()
# BUG: SGD with lr=0.001 (well-tuned for Adam) converges far more slowly
# because SGD lacks Adam's adaptive per-parameter learning rates (1st/2nd moment estimates)
optimizer = optim.SGD(model.parameters(), lr=0.001)

for epoch in range(10):
    for images, labels in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()

    correct = total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            preds = model(images).argmax(1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
    print(f"Epoch {epoch+1}  test acc={correct/total:.4f}")
