# visualize_tiny_mnist.py
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os

# Import your network definition
from tiny_mnist import TinyMNIST974 as TinyMNIST

# --------------------------
# Config
# --------------------------
checkpoint_path = "tiny_mnist_blockwise.pt"   # path to the .pt file you saved
n_show = 10                                   # number of images to visualize
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------
# Load model + checkpoint
# --------------------------
model = TinyMNIST().to(device)
if not os.path.exists(checkpoint_path):
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

state_dict = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(state_dict, strict=False)
model.eval()

# --------------------------
# Prepare MNIST data
# --------------------------
tfm = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
test_ds = datasets.MNIST(root="./data", train=False, download=True, transform=tfm)
test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)

# # --------------------------
# # Evaluate performance
# # --------------------------
# total_loss, correct, total = 0.0, 0, 0
# all_preds, all_labels = [], []
# with torch.no_grad():
#     for xb, yb in test_loader:
#         xb, yb = xb.to(device), yb.to(device)
#         logits = model(xb)
#         loss = F.cross_entropy(logits, yb, reduction="sum")
#         total_loss += loss.item()
#         preds = logits.argmax(dim=1)
#         correct += (preds == yb).sum().item()
#         total += yb.size(0)
#         all_preds.append(preds.cpu().numpy())
#         all_labels.append(yb.cpu().numpy())
#
# avg_loss = total_loss / total
# acc = correct / total
# print(f"Test accuracy: {acc*100:.2f}% | Avg NLL: {avg_loss:.4f}")

# --------------------------
# Visualization of predictions
# --------------------------
# Choose random subset of samples
n_show = min(n_show, len(test_ds))
indices = np.random.choice(len(test_ds), n_show, replace=False)
images = torch.stack([test_ds[i][0] for i in indices])
labels = torch.tensor([test_ds[i][1] for i in indices])

model.eval()
with torch.no_grad():
    logits = model(images.to(device))
    probs = F.softmax(logits, dim=1).cpu().numpy()
    preds = np.argmax(probs, axis=1)

# Plot
fig, axes = plt.subplots(2, n_show // 2, figsize=(1.8*n_show, 4))
axes = axes.flatten()

for i, ax in enumerate(axes):
    img = images[i].squeeze(0).numpy()
    ax.imshow(img, cmap="gray")
    ax.axis("off")
    true_lbl = labels[i].item()
    pred_lbl = preds[i]
    conf = probs[i][pred_lbl]
    color = "green" if pred_lbl == true_lbl else "red"
    ax.set_title(f"Pred: {pred_lbl}\nTrue: {true_lbl}\n({conf*100:.1f}%)",
                 color=color, fontsize=8)

plt.tight_layout()
# plt.show()
plt.savefig("plots/federated_predictions.png")

# --------------------------
# Optional: confidence bar plot
# --------------------------
fig2, ax2 = plt.subplots(figsize=(8, 4))
ax2.bar(range(10), probs[0])
ax2.set_xticks(range(10))
ax2.set_xlabel("Class")
ax2.set_ylabel("Probability")
ax2.set_title(f"Example 0 → predicted {preds[0]} (true {labels[0].item()})")
# plt.show()
plt.savefig("plots/federated_predictions_bar.png")