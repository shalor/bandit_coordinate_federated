# blockwise_dyadic_trainer.py
import math
import os
import random
from dataclasses import dataclass
from typing import List, Tuple, Dict, Iterable

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
# from torch.nn.utils.stateless import functional_call
from torch.func import functional_call

# --- Import your tiny model ---
from tiny_mnist import TinyMNIST974 as TinyMNIST

# ----------------------------
# Utilities: flatten/unflatten
# ----------------------------
@dataclass
class TensorSlice:
    name: str
    shape: torch.Size
    n: int
    start: int
    end: int  # exclusive

def flatten_params(named_params: Iterable[Tuple[str, torch.Tensor]]) -> Tuple[torch.Tensor, List[TensorSlice]]:
    """Flatten named parameters to a single 1-D vector and return slices metadata."""
    vecs = []
    meta: List[TensorSlice] = []
    offset = 0
    for name, p in named_params:
        n = p.numel()
        vecs.append(p.detach().flatten())
        meta.append(TensorSlice(name=name, shape=p.shape, n=n, start=offset, end=offset+n))
        offset += n
    flat = torch.cat(vecs) if vecs else torch.empty(0)
    return flat, meta

def vector_to_paramdict(vec: torch.Tensor, meta: List[TensorSlice], base_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Build a param dict mapping param names -> tensors **as views of vec or copies**, so
    autograd w.r.t. vec works (slicing is differentiable).
    Non-parameter buffers (if any) are taken from the model state via base_state.
    """
    param_map: Dict[str, torch.Tensor] = {}
    for sl in meta:
        view = vec.narrow(0, sl.start, sl.n).view(sl.shape)
        param_map[sl.name] = view
    # nn.Module buffers won't appear here; functional_call only needs parameter mapping.
    return param_map

# --------------
# Data & device
# --------------
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_tfm = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# Use full test set as validation by default; you can switch to a subset for speed
_val_full = datasets.MNIST(root="./data", train=False, download=True, transform=_tfm)
_val_idx = list(range(len(_val_full)))  # or use a subset: list(range(2000))
_val_ds = Subset(_val_full, _val_idx)
_val_loader = DataLoader(_val_ds, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)

# -------------
# Loss wrapper
# -------------
@torch.no_grad()
def avg_nll(model, params_dict) -> float:
    """Average NLL on the fixed validation loader with a given params dict."""
    loss_sum, n = 0.0, 0
    for xb, yb in _val_loader:
        xb = xb.to(_device, non_blocking=True)
        yb = yb.to(_device, non_blocking=True)
        logits = functional_call(model, params_dict, (xb,))
        loss = F.cross_entropy(logits, yb, reduction="sum")
        loss_sum += float(loss.item())
        n += yb.numel()
    return loss_sum / max(n, 1)

def nll_and_grad(model, vec: torch.Tensor, meta: List[TensorSlice]) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute average NLL and ∂NLL/∂vec for the whole vector (you can slice the block you need).
    """
    vec = vec.detach().clone().requires_grad_(True)
    total_loss = 0.0
    for xb, yb in _val_loader:
        xb = xb.to(_device, non_blocking=True)
        yb = yb.to(_device, non_blocking=True)
        params = vector_to_paramdict(vec, meta, {})
        logits = functional_call(model, params, (xb,))
        total_loss = total_loss + F.cross_entropy(logits, yb, reduction="sum")
    total_loss = total_loss / max(len(_val_ds), 1)
    total_loss.backward()
    grad = vec.grad.detach()
    return total_loss.detach(), grad

# ---------------------------
# Blockwise dyadic optimizer
# ---------------------------
@dataclass
class BlockConfig:
    block_size: int = 5        # dims per block (3–5 recommended)
    levels: int = 4            # dyadic refinement levels per block
    grad_step: bool = True     # do a local gradient step after dyadic search
    eta0: float = 1e-1         # base step size for gradient step
    eta_decay: float = 0.5     # multiply eta by this every epoch
    bounds_radius: float = 0.2 # per-parameter symmetric bounds around current center
    shuffle_blocks: bool = True

class BlockwiseDyadicTrainer:
    def __init__(self, model: torch.nn.Module, cfg: BlockConfig):
        self.model = model.to(_device).eval()
        # Flatten initial parameters
        flat, meta = flatten_params(self.model.named_parameters())
        self.center = flat.to(_device).clone()  # current global vector θ
        self.meta = meta
        self.D = self.center.numel()
        self.cfg = cfg
        self.eta = cfg.eta0

    def iter_blocks(self) -> List[List[int]]:
        idx = list(range(self.D))
        if self.cfg.shuffle_blocks:
            random.shuffle(idx)
        bs, blocks = self.cfg.block_size, []
        for i in range(0, self.D, bs):
            blocks.append(idx[i:i+bs])
        return blocks

    @staticmethod
    def _child_bounds(lo: torch.Tensor, hi: torch.Tensor, bits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Split a k-dim hyper-rectangle [lo,hi] into 2^k subrectangles.
        Return the (lo,hi) for one child specified by 'bits' in {0,1}^k.
        """
        mid = (lo + hi) / 2.0
        child_lo = torch.where(bits == 0, lo, mid)
        child_hi = torch.where(bits == 0, mid, hi)
        return child_lo, child_hi

    def _eval_vec(self, vec: torch.Tensor) -> float:
        with torch.no_grad():
            params = vector_to_paramdict(vec, self.meta, {})
            return avg_nll(self.model, params)

    def _block_greedy_dyadic(self, block_idx: List[int], levels: int) -> Tuple[torch.Tensor, float]:
        """
        Greedy dyadic refinement: at each level, evaluate 2^k children centers and keep the best.
        Returns the best block center and its loss.
        """
        k = len(block_idx)
        device = self.center.device

        # Initial per-dim bounds around current center
        c = self.center[block_idx]
        radius = torch.full_like(c, self.cfg.bounds_radius)
        lo = c - radius
        hi = c + radius

        best_center = c.clone()
        # Evaluate current center loss once
        vec_tmp = self.center.clone()
        vec_tmp[block_idx] = best_center
        best_loss = self._eval_vec(vec_tmp)

        for lvl in range(levels):
            # Enumerate 2^k children
            best_child_loss = float("inf")
            best_child_lo, best_child_hi = None, None

            # Precompute mid and half-width; but we use child bounds properly via bits
            for mask in range(1 << k):
                bits = torch.tensor([(mask >> j) & 1 for j in range(k)], device=device, dtype=torch.int64)
                child_lo, child_hi = self._child_bounds(lo, hi, bits)
                child_center = (child_lo + child_hi) / 2.0

                vec_try = self.center.clone()
                vec_try[block_idx] = child_center
                loss = self._eval_vec(vec_try)
                if loss < best_child_loss:
                    best_child_loss = loss
                    best_child_lo, best_child_hi = child_lo, child_hi
                    best_center = child_center

            # Move into the best child for the next level
            lo, hi = best_child_lo, best_child_hi
            best_loss = min(best_loss, best_child_loss)

        return best_center, best_loss

    def _block_grad_step(self, block_idx: List[int]) -> Tuple[torch.Tensor, float]:
        """One gradient step restricted to block indices (projected to bounds around current block center)."""
        # Compute full gradient once (shared for all blocks would be cheaper; here we do per-block for simplicity)
        loss, g = nll_and_grad(self.model, self.center, self.meta)
        g_block = g[block_idx]
        if torch.isnan(g_block).any():
            return self.center.clone(), float(loss)

        # Step only on the selected coordinates
        step = -self.eta * g_block
        new_vec = self.center.clone()
        new_vec[block_idx] = new_vec[block_idx] + step

        # Optional: project to a small box around the *pre-step* values to avoid drift
        c = self.center[block_idx]
        radius = torch.full_like(c, self.cfg.bounds_radius)
        lo = c - radius
        hi = c + radius
        new_vec[block_idx] = torch.minimum(torch.maximum(new_vec[block_idx], lo), hi)

        new_loss = self._eval_vec(new_vec)
        # Accept if better
        if new_loss < float(loss):
            return new_vec, new_loss
        else:
            return self.center.clone(), float(loss)

    def run(self, epochs: int = 5, log_path: str = "logs/block_dyadic.log", save_best: str = "tiny_mnist_blockwise.pt"):
        os.makedirs(os.path.dirname(log_path), exist_ok=True) if os.path.dirname(log_path) else None
        best_vec = self.center.clone()
        best_loss = self._eval_vec(best_vec)

        with open(log_path, "a", encoding="utf-8") as fp:
            for ep in range(1, epochs + 1):
                blocks = self.iter_blocks()
                fp.write(f"# Epoch {ep} | blocks={len(blocks)} | eta={self.eta:.3e}\n")
                for b_ix, block in enumerate(blocks, 1):
                    # Dyadic greedy refinement on this block
                    new_block_center, dy_loss = self._block_greedy_dyadic(block, self.cfg.levels)
                    vec_candidate = self.center.clone()
                    vec_candidate[block] = new_block_center
                    dy_total = self._eval_vec(vec_candidate)

                    # Optional gradient step on the same block
                    if self.cfg.grad_step:
                        self.center = vec_candidate  # adopt dyadic improvement before grad
                        vec_after_grad, grad_total = self._block_grad_step(block)
                        if grad_total <= dy_total:
                            self.center = vec_after_grad
                            cur_loss = grad_total
                        else:
                            self.center = vec_candidate
                            cur_loss = dy_total
                    else:
                        # Just adopt dyadic improvement if better
                        if dy_total <= self._eval_vec(self.center):
                            self.center = vec_candidate
                        cur_loss = self._eval_vec(self.center)

                    if cur_loss < best_loss:
                        best_loss = cur_loss
                        best_vec = self.center.clone()
                        fp.write(f"Epoch {ep} Block {b_ix}/{len(blocks)} | NEW_BEST {best_loss:.6f}\n")
                        fp.flush()

                # decay step size per epoch
                self.eta = max(self.eta * self.cfg.eta_decay, 1e-4)

                # Save checkpoint each epoch if improved
                params = vector_to_paramdict(best_vec, self.meta, {})
                # Turn into a regular state_dict for saving
                # We need names aligned with model.named_parameters order:
                sd = {k: v.detach().cpu() for k, v in params.items()}
                torch.save(sd, save_best)

                print(f"Epoch {ep:02d} | best NLL so far: {best_loss:.6f} | saved -> {save_best}")

        return best_vec, best_loss

# -------------------
# Main entry point
# -------------------
def main():
    # Build model and trainer
    model = TinyMNIST().to(_device).eval()

    print("Starting training...")

    cfg = BlockConfig(
        block_size=5,       # try 3–5
        levels=3,           # dyadic refinement steps per block
        grad_step=True,     # local gradient step per block
        eta0=1e-1,
        eta_decay=0.7,
        bounds_radius=0.15, # small neighborhood per-block to keep updates stable
        shuffle_blocks=True
    )

    trainer = BlockwiseDyadicTrainer(model, cfg)
    best_vec, best_loss = trainer.run(
        epochs=5,
        log_path="logs/block_dyadic.log",
        save_best="tiny_mnist_blockwise.pt"
    )

    print("Done.")
    print(f"Best validation NLL: {best_loss:.6f}")
    print(f"Saved best params (vectorized) length: {best_vec.numel()}")

if __name__ == "__main__":
    main()
