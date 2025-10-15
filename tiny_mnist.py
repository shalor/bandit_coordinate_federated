# tiny_mnist_974.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

class TinyMNIST974(nn.Module):
    """
    ~974 trainable params:
      conv1: (1 -> 8) 3x3, s=2, p=1, bias=False         ->   72
      dw2  : depthwise (8 -> 8) 3x3, s=2, p=1, groups=8 ->   72
      pw2  : pointwise (8 -> 12) 1x1, bias=False        ->   96
      dw3  : depthwise (12 -> 12) 3x3, s=1, p=1         ->  108
      pw3  : pointwise (12 -> 28) 1x1, bias=False       ->  336
      fc   : Linear(28 -> 10) (bias=True)               ->  280 + 10 = 290
      TOTAL                                               =  974
    """
    def __init__(self):
        super().__init__()
        # 28x28 -> 14x14, channels: 1->8
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, stride=2, padding=1, bias=False)

        # Depthwise-separable block 1: 14x14 -> 7x7, 8ch -> 12ch
        self.dw2   = nn.Conv2d(8, 8, kernel_size=3, stride=2, padding=1, groups=8, bias=False)
        self.pw2   = nn.Conv2d(8, 12, kernel_size=1, bias=False)

        # Depthwise-separable block 2: 7x7 -> 7x7, 12ch -> 28ch
        self.dw3   = nn.Conv2d(12, 12, kernel_size=3, stride=1, padding=1, groups=12, bias=False)
        self.pw3   = nn.Conv2d(12, 28, kernel_size=1, bias=False)

        # Global average pooling -> 1x1, then linear classifier
        self.gap   = nn.AdaptiveAvgPool2d(1)
        self.fc    = nn.Linear(28, 10, bias=True)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.pw2(F.relu(self.dw2(x))))
        x = F.relu(self.pw3(F.relu(self.dw3(x))))
        x = self.gap(x).flatten(1)  # (B, 28)
        return self.fc(x)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# --- Minimal train/eval harness (optional to run) ---
def get_loaders(batch_size=128):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=tfm)
    test_ds  = datasets.MNIST(root="./data", train=False, download=True, transform=tfm)
    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True),
            DataLoader(test_ds,  batch_size=512, shuffle=False, num_workers=2, pin_memory=True))

def train_one_epoch(model, loader, opt, device):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        loss_sum += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)
    return loss_sum / total, correct / total

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss_sum += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)
    return loss_sum / total, correct / total

# if __name__ == "__main__":
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model = TinyMNIST974().to(device)
#     print("Trainable parameters:", count_params(model))  # should print 974
#
#     train_loader, test_loader = get_loaders(batch_size=128)
#     opt = torch.optim.Adam(model.parameters(), lr=1e-3)
#
#     epochs = 5  # try 10–15 for a stronger result
#     for ep in range(1, epochs + 1):
#         tr_loss, tr_acc = train_one_epoch(model, train_loader, opt, device)
#         te_loss, te_acc = evaluate(model, test_loader, device)
#         print(f"Epoch {ep:02d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | test loss {te_loss:.4f} acc {te_acc:.4f}")
