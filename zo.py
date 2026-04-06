import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

batch_size = 256
test_batch_size = 512
epochs = 20

lr = 5e-4
eps = 1e-3

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)


transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])

train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=False)

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
).to(device)

for epoch in range(1, epochs + 1):
    model.train()

    for step, (x, y) in enumerate(train_loader, start=1):
        x = x.to(device)
        y = y.to(device)


        zs = []
        with torch.no_grad():
            for p in model.parameters():
                z = torch.randn_like(p)
                zs.append(z)
                p.add_(eps * z)   # theta -> theta + eps*z

        loss_plus_per_sample = F.cross_entropy(model(x), y, reduction="none")

        # theta + eps*z -> theta - eps*z
        with torch.no_grad():
            for p, z in zip(model.parameters(), zs):
                p.add_(-2.0 * eps * z)

        loss_minus_per_sample = F.cross_entropy(model(x), y, reduction="none")

        ghat_per_sample = (loss_plus_per_sample - loss_minus_per_sample) / (2.0 * eps)
        ghat = ghat_per_sample.mean()

        # restore theta
        with torch.no_grad():
            for p, z in zip(model.parameters(), zs):
                p.add_(eps * z)

        with torch.no_grad():
            for p, z in zip(model.parameters(), zs):
                p.add_(-lr * ghat * z)

    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = F.cross_entropy(logits, y, reduction="sum")
            test_loss += loss.item()

            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    test_loss /= total
    test_acc = 100.0 * correct / total

    print(f"epoch {epoch} test_loss {test_loss:.4f} test_acc {test_acc:.2f}%")
