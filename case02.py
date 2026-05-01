# Case 2 — Bug: batch_size=1 (extremely slow, very noisy gradients)
# Original: batch_size=64
# Changed:  batch_size=1

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(root='data', train=True, transform=transform, download=True)
# BUG: batch_size=1 means 54,000 gradient steps per epoch — extremely slow and noisy
train_loader  = DataLoader(train_dataset, batch_size=1, shuffle=True)

test_dataset = datasets.MNIST(root='data', train=False, transform=transform, download=True)
test_loader  = DataLoader(test_dataset, batch_size=1000)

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
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(1):
    for i, (images, labels) in enumerate(train_loader):
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        if i % 5000 == 0:
            print(f"Step {i}  loss={loss.item():.4f}")
