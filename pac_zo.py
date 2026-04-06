import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from utils import SubsetAwareDataset
from utils import get_noise_var, update_p

# PAC privacy parameters
mi = 1
m = 128
secret_id = np.random.randint(m)
p = np.ones(m) / m

batch_size = 256
test_batch_size = 512
epochs = 10

lr = 5e-4
eps = 1e-3

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])

train_dataset = SubsetAwareDataset(datasets.MNIST(root="./data", train=True, download=True, transform=transform), m=m)
test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

# now fix all randomness in torch (we don't fix randomness in numpy which will be used by pac privacy, but the training mechanism itself is derandomized)
random_seed = 42
torch.manual_seed(random_seed)
torch.cuda.manual_seed_all(random_seed)

train_loader = DataLoader(train_dataset, batch_size=batch_size * 2, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=False)

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
).to(device)

number_of_steps = len(train_loader) * epochs
per_step_mi = mi / number_of_steps
print(f"per_step_mi: {per_step_mi:.6f}")

for epoch in range(1, epochs + 1):
    model.train()

    for step, (x, y, membership_vector) in enumerate(train_loader, start=1):
        x = x.to(device)
        y = y.to(device)

        zs = []
        with torch.no_grad():
            for param in model.parameters():
                z = torch.randn_like(param)
                zs.append(z)
                param.add_(eps * z)   # theta -> theta + eps*z

        loss_plus_per_sample = F.cross_entropy(model(x), y, reduction="none")

        # theta + eps*z -> theta - eps*z
        with torch.no_grad():
            for param, z in zip(model.parameters(), zs):
                param.add_(-2.0 * eps * z)

        loss_minus_per_sample = F.cross_entropy(model(x), y, reduction="none")

        ghat_per_sample = (loss_plus_per_sample - loss_minus_per_sample) / (2.0 * eps)
        ghat_per_sample = ghat_per_sample.detach().cpu().numpy().astype(np.float64)
        
        # membership_vector is a binary vector of shape (batch_size * 2, m)
        # for each of the m candidate subsets, we compute the average ghat over the samples that belong to that subset (according to membership_vector)
        # m_possible_ghats should be of shape (m,)
        # TODO: this should be vectorized
        m_possible_ghats = np.zeros(m, dtype=np.float64)
        for subset_id in range(membership_vector.size(1)):
            subset_mask = membership_vector[:, subset_id]  # shape: (batch_size * 2,)
            if subset_mask.sum() > 0:
                subset_ghat = ghat_per_sample[subset_mask].mean()
            else:
                subset_ghat = 0.0
            m_possible_ghats[subset_id] = subset_ghat

        noise_var = get_noise_var(p, m_possible_ghats, per_step_mi)
        priv_ghat = m_possible_ghats[secret_id] + np.random.normal(0, np.sqrt(noise_var))
        p = update_p(p, m_possible_ghats, priv_ghat, noise_var)

        # clip priv_ghat to be within in (-1, 1) so it doesn't explode
        priv_ghat = max(min(priv_ghat, 1.0), -1.0)

        # restore model weights
        with torch.no_grad():
            for param, z in zip(model.parameters(), zs):
                param.add_(eps * z)

        with torch.no_grad():
            for param, z in zip(model.parameters(), zs):
                param.add_(-lr * priv_ghat * z)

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
