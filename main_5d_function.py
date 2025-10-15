import math
import os
import sys
from dataclasses import dataclass
from itertools import product
from typing import Callable, Dict, List, Tuple, Optional, Sequence
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt

def plot_for_paper(
    y: Sequence[float],
    x: Optional[Sequence[float]] = None,
    *,
    xlabel: str = "",
    ylabel: str = "",
    title: str = "",
    save: Optional[str] = None,           # e.g., "figure.png", "figure.pdf", "figure.svg"
    dpi: int = 300,
    figsize: Tuple[float, float] = (6, 4),
    show_points: bool = False,
    yscale: str = "linear",               # "linear" or "log" (semilogy)
    positive_floor: Optional[float] = None, # if set and y<=0, replace with this (e.g., 1e-12)
):
    """Paper-friendly 1D plot using matplotlib; set yscale='log' for semilogy."""
    y = np.asarray(y, dtype=float)
    if x is None:
        x = np.arange(len(y), dtype=float)
    else:
        x = np.asarray(x, dtype=float)
        if x.shape != y.shape:
            raise ValueError("x and y must have the same length.")

    # Handle semilogy requirements
    y_plot = y
    if yscale == "log":
        if positive_floor is not None:
            y_plot = np.where(y > 0, y, float(positive_floor))
        if np.any(y_plot <= 0):
            raise ValueError("yscale='log' requires strictly positive y values. "
                             "Pass positive_floor to floor non-positives.")

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    if yscale == "log":
        ax.set_yscale("log")

    if show_points:
        ax.plot(x, y_plot, linewidth=1.6, marker="o", markersize=3)
    else:
        ax.plot(x, y_plot, linewidth=1.6)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.7)
    ax.tick_params(axis="both", which="both", direction="in")
    ax.margins(x=0)
    fig.tight_layout()

    if save is not None:
        fig.savefig(save, bbox_inches="tight")
    return fig, ax

def get_next_step_size(m) -> List[Tuple[float,int]]:
    step_size = 1 / (m * m)
    m = m + 1
    return [step_size, m]

def default_bounds_pi_4pi() -> List[Tuple[float, float]]:
    """[-pi*i, 4pi*i] for i=1..5 — same as your sampler defaults."""
    return [(-math.pi * i, 4.1 * math.pi * i) for i in range(1, dimension+1)]


def project_to_box(x: np.ndarray, bounds: List[Tuple[float, float]]) -> np.ndarray:
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    return np.minimum(np.maximum(x, lo), hi)


def gradient_descent_steps(
    x0: np.ndarray,
    grad_fn: Callable[[np.ndarray], np.ndarray],
    N: int,
    *,
    bounds: Optional[List[Tuple[float, float]]] = None,
    eta_fn: Optional[Callable[[int, np.ndarray], float]] = None,
    f: Optional[Callable[[np.ndarray], float]] = None,  # pass if you want objective tracking
    log_path: Optional[str] = None,
    m: Optional[int] = 1
) -> Dict:
    """
    Perform exactly N gradient-descent steps with eta(m) = 1/m^2 by default.
    - Projects to 'bounds' after each step (defaults to [-pi*i, 4pi*i]).
    - If `f` is provided, records objective values per step.
    - If `log_path` is provided, appends a line per step (step, ||g||, eta, f, x[:3] preview).

    Returns:
      {
        "x": final_point,
        "history": [
            {"m": m, "eta": eta, "grad_norm": ..., "f": fval or None}
          ]
      }
    """

    if bounds is None:
        bounds = default_bounds_pi_4pi()
    if eta_fn is None:
        # default schedule: eta(m) = 1 / m^2
        [eta_fn, m] = get_next_step_size(m)
        # eta_fn = lambda m, x: 1.0 / ((m+2) * (m+2))

    x = np.array(x0, dtype=float).copy()
    hist = []

    # Prepare logging if requested
    fp = None
    if log_path is not None:
        import os, datetime
        os.makedirs(os.path.dirname(log_path), exist_ok=True) if os.path.dirname(log_path) else None
        fp = open(log_path, "a", encoding="utf-8")
        fp.write(f"# GD start {datetime.datetime.now().isoformat()} | N={N}\n")
        fp.flush()

    try:
        for m_idx in range(m, N + m):
            g = np.array(grad_fn(x), dtype=float)
            grad_norm = float(np.linalg.norm(g))
            eta, m = get_next_step_size(m_idx)# eta_fn#float(eta_fn(m, x))
            x = x - eta * g
            x = project_to_box(x, bounds)
            fval = None
            if f is not None:
                fval = float(f(x))

            hist.append({"m": m, "eta": eta, "grad_norm": grad_norm, "f": fval})

            if fp is not None:
                # keep log concise; show first 3 coords
                fp.write(
                    f"{m}\teta={eta:.3e}\t||g||={grad_norm:.3e}"
                    + (f"\tf={fval:.6f}" if fval is not None else "")
                    + f"\tx[:5]=[{x[0]:.4f},{x[1]:.4f},{x[2]:.4f},{x[3]:.4f},{x[4]:.4f}]"
                    + f"\tx0=[{np.array(x0, dtype=float).copy()}]\n"
                )
                fp.flush()
    finally:
        if fp is not None:
            try:
                fp.flush()
            finally:
                fp.close()

    return {"x": x, "history": hist, "m": m}


dimension = 5

def rastrigin5_no_const(x: np.ndarray) -> float:
    """f(x) = sum_{i=1}^5 (x_i^2 - 10*cos(2*pi*x_i))"""
    return float((30.0 * dimension + np.sum(x**2 - 30.0 * np.cos(2.0 * math.pi * x)))/(30.0*dimension))

def gradient_rastrigin5_no_const(x: np.ndarray) -> np.ndarray:
    """f(x) = sum_{i=1}^5 (x_i^2 - 10*cos(2*pi*x_i))"""
    # res = 2*x + 2 * math.pi * 30.0 * np.sin(2.0 * math.pi * x)
    # print(x)
    # print(res)
    # if np.isnan(res).any():
    #     sys.exit(1)
    return 2*x + 2 * math.pi * 30.0 * np.sin(2.0 * math.pi * x)



@dataclass
class Cube:
    lo: np.ndarray          # shape (5,)
    hi: np.ndarray          # shape (5,)
    level: int
    f_center: Optional[float] = None
    f_min: Optional[float] = None  # Lipschitz lower bound for this cube

    @property
    def center(self) -> np.ndarray:
        return (self.lo + self.hi) / 2.0

    @property
    def widths(self) -> np.ndarray:
        return (self.hi - self.lo)

    def compute_lower_bound(self, L_per_dim: float) -> float:
        """
        Lipschitz lower bound using per-dimension constant L_per_dim:
        f_min >= f(center) - sum_i L_i * (width_i/2), with L_i <= L_per_dim.
        """
        assert self.f_center is not None, "f_center must be set before computing lower bound."
        margin = L_per_dim * float(np.sum(self.widths)) / 2.0
        self.f_min = self.f_center - margin
        return self.f_min


def split_cube(c: Cube) -> List[Cube]:
    """Split a 5D cube into 2^5 children by halving each coordinate range."""
    lo, hi = c.lo, c.hi
    mid = (lo + hi) / 2.0

    children = []
    for bits in product([0, 1], repeat=dimension):  # 2^d children in d dimensions
        b = np.array(bits)
        child_lo = np.where(b == 0, lo, mid)
        child_hi = np.where(b == 0, mid, hi)
        children.append(Cube(child_lo, child_hi, c.level + 1))
    return children

def _interval_bounds_for_point(xi: float, L: float, U: float, level: int) -> Tuple[float, float, int]:
    """
    Given a scalar point xi in [L,U], return the dyadic sub-interval [lo,hi] at 'level'
    that contains xi, and its integer index j in {0,...,2^level-1}.
    """
    K = 1 << level  # 2^level
    width = (U - L) / K
    # Handle xi at the right boundary robustly
    j = int(np.floor((xi - L) / width))
    if j < 0:
        j = 0
    elif j >= K:  # happens if xi==U due to floating error
        j = K - 1
    lo = L + j * width
    hi = lo + width
    return lo, hi, j


def compute_cube_bounds_for_point(
    x: np.ndarray,
    level: int,
    bounds: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, ...]]:
    """
    Vectorized wrapper: for a 5D point x, compute the per-dim dyadic sub-cube bounds
    at 'level' and return (lo, hi, idx_tuple).
    """
    if bounds is None:
        bounds = default_bounds_pi_4pi()
    lo = np.empty(5, dtype=float)
    hi = np.empty(5, dtype=float)
    idx = []
    for d in range(5):
        ld, hd, jd = _interval_bounds_for_point(float(x[d]), bounds[d][0], bounds[d][1], level)
        lo[d], hi[d] = ld, hd
        idx.append(jd)
    return lo, hi, tuple(idx)


def insert_cube_from_point(
    frontier: List[Cube],
    x: np.ndarray,
    value_at_x: Optional[float],
    level: int,
    *,
    bounds: Optional[List[Tuple[float, float]]] = None,
    L_per_dim: float = 38.0 * math.pi,
    f: Optional[Callable[[np.ndarray], float]] = None,  # used only if value_at_x is None
    enforce_within_bounds: str = "error",               # "error" | "clip" | "ignore"
    dedup: bool = True,
    dedup_tol: float = 1e-12,
) -> Tuple[Cube, bool]:
    """
    Construct a level-`level` cube whose center is exactly `x`, compute f_center and f_min,
    and (optionally) insert it into `frontier`.

    The dyadic target half-width in dim i is:
        half_i = (bounds[i][1] - bounds[i][0]) / (2^(level+1))

    Behavior near domain boundaries is controlled by `enforce_within_bounds`:
      - "error": raise if (x_i - half_i, x_i + half_i) exceeds [L_i, U_i]
      - "clip": shrink half_i so the centered cube fits (keeps x as center)
      - "ignore": allow out-of-bounds intervals

    Returns:
      (cube, inserted_bool)
    """
    if bounds is None:
        bounds = default_bounds_pi_4pi()
    x = np.asarray(x, dtype=float)
    assert x.shape == (5,), "x must be a 5D vector"
    assert len(bounds) == 5, "bounds must have 5 entries"
    assert level >= 0, "level must be non-negative"

    L = np.array([b[0] for b in bounds], dtype=float)
    U = np.array([b[1] for b in bounds], dtype=float)

    # Target half-widths from dyadic level
    K = 2 ** level
    full_widths = (U - L) / K               # width of a level-`level` sub-interval
    half = full_widths / 2.0                # half-width so that x is the center

    if enforce_within_bounds == "error":
        if np.any(x - half < L - 1e-15) or np.any(x + half > U + 1e-15):
            raise ValueError(
                "Centered cube would exceed global bounds. "
                "Use enforce_within_bounds='clip' or lower the level."
            )
        lo = x - half
        hi  = x + half

    elif enforce_within_bounds == "clip":
        # shrink per-dim half-width to fit while keeping x as center
        max_left  = x - L
        max_right = U - x
        feasible_half = np.minimum.reduce([half, max_left, max_right])
        feasible_half = np.maximum(feasible_half, 0.0)
        lo = x - feasible_half
        hi = x + feasible_half

    elif enforce_within_bounds == "ignore":
        lo = x - half
        hi = x + half
    else:
        raise ValueError("enforce_within_bounds must be 'error', 'clip', or 'ignore'")

    c = Cube(lo=lo, hi=hi, level=level)

    # f_center at x (center)
    if value_at_x is not None:
        c.f_center = float(value_at_x)
    else:
        if f is None:
            raise ValueError("Provide either value_at_x or a callable f to evaluate f(x).")
        c.f_center = float(f(x))

    # Lipschitz lower bound using your existing center-based routine
    c.compute_lower_bound(L_per_dim)

    # Deduplicate by (level, center) within a tolerance
    inserted = True
    if dedup:
        for e in frontier:
            if e.level == c.level and np.allclose(e.center, c.center, atol=dedup_tol, rtol=0.0):
                inserted = False
                break

    if inserted:
        frontier.append(c)

    return c, inserted

def incremental_dyadic_sampling_pruned(
    f: Callable[[np.ndarray], float],
    max_levels: int = 3,
    bounds: List[Tuple[float, float]] | None = None,
    L_per_dim: float =  math.pi / 15,  # each dimension's Lipschitz constant <= 38π
    log_path: Optional[str] = None,     # <-- NEW: append logs here
    fsync: bool = False,                # <-- NEW: force fsync after each write (safer, slower)
) -> Dict:
    """
    Incremental dyadic sampler with Lipschitz pruning + robust logging.
    - Domain default: [(-pi*i, 4*pi*i) for i=1..5]
    - For each child cube: compute f(center) and lower bound
        f_min = f(center) - L_per_dim * sum(width_i)/2
      If current global best < f_min, prune the child permanently.

    Logs one line per level to both stdout and `log_path` (if provided).
    """
    m = 1
    if bounds is None:
        bounds = [(-math.pi * i, 4.1 * math.pi * i) for i in range(1, dimension+1)]
    assert len(bounds) == dimension

    # Prepare log file (append mode). We keep it open and flush per-level.
    log_fp = None
    if log_path is not None:
        os.makedirs(os.path.dirname(log_path), exist_ok=True) if os.path.dirname(log_path) else None
        log_fp = open(log_path, "a", encoding="utf-8")
        header = f"# start {datetime.now().isoformat()} | bounds={bounds} | L_per_dim={L_per_dim}\n"
        log_fp.write(header)
        log_fp.flush()
        if fsync:
            os.fsync(log_fp.fileno())

    def log_line(msg: str) -> None:
        print(msg)
        if log_fp is not None:
            log_fp.write(msg + "\n")
            log_fp.flush()
            if fsync:
                os.fsync(log_fp.fileno())

    try:
        root = Cube(
            lo=np.array([b[0] for b in bounds], dtype=float),
            hi=np.array([b[1] for b in bounds], dtype=float),
            level=0,
        )

        # Evaluate root center and its lower bound
        root.f_center = f(root.center)
        root.compute_lower_bound(L_per_dim)

        best_x = root.center.copy()
        best_val = root.f_center

        history = [{
            "level": 0,
            "frontier_size_start": 1,
            "children_generated": 0,
            "kept_children": 0,
            "pruned_children": 0,
            "frontier_size_end": 1,
            "iter_best_x": best_x.copy(),
            "iter_best_val": best_val,
            "global_best_x": best_x.copy(),
            "global_best_val": best_val,
        }]

        frontier: List[Cube] = [root]
        log_line(f"{datetime.now().isoformat()} | level=0 | active=1 | best_val={best_val:.6f}")
        optimal_cube = root

        activeCubes: List[int] = [1]
        accumulatedRegret: List[float] = [0]
        # Refinement loop
        for level in range(1, max_levels + 1):
            iter_best_x: Optional[np.ndarray] = None
            iter_best_val = float("inf")
            frontier_size_start = len(frontier)

            provisional_children: List[Cube] = []
            children_generated = 0
            level_regret = 0
            # 1) Split and evaluate all new child centers
            for cube in frontier:
                for child in split_cube(cube):
                    x = child.center
                    val = f(x)
                    child.f_center = val
                    child.compute_lower_bound(L_per_dim/math.sqrt(level))
                    provisional_children.append(child)
                    children_generated += 1
                    level_regret += val
                    # Update iteration/global best from the actually evaluated value at center
                    if val < iter_best_val:
                        iter_best_val = val
                        iter_best_x = x
                    if val < best_val:
                        best_val = val
                        best_x = x
                        optimal_cube = cube

            # 2) Prune using the final best_val of this level
            next_frontier: List[Cube] = []
            pruned_children = 0
            for child in provisional_children:
                if best_val < child.f_min:  # strictly smaller than lower bound -> prune forever
                    pruned_children += 1
                else:
                    next_frontier.append(child)

            frontier = next_frontier

            absolute_max = 2 ** (dimension * level)                  # theoretical max with no pruning from root
            max_from_frontier = frontier_size_start * (2**dimension)      # max possible this round

            if len(frontier) == 0:
                next_frontier.append(optimal_cube)
                pruned_children -= 1
            kept_children = len(frontier)

            msg = (
                f"{datetime.now().isoformat()} | level={level} | SAMP | "
                f"active={len(frontier)} | generated={children_generated} | "
                f"kept={kept_children} | pruned={pruned_children} | "
                f"max_no_prune={absolute_max} | max_from_frontier={max_from_frontier} | "
                f"best_val_samp={best_val:.6f} | "
                f"optimal_point={best_x}"
            )
            log_line(msg)

            activeCubes.append(len(frontier))
            accumulatedRegret.append(level_regret+accumulatedRegret[-1])

            history.append({
                "level": level,
                "frontier_size_start": frontier_size_start,
                "children_generated": children_generated,
                "kept_children": kept_children,
                "pruned_children": pruned_children,
                "frontier_size_end": len(frontier),
                "absolute_max": absolute_max,
                "max_from_frontier": max_from_frontier,
                "iter_best_x": iter_best_x.copy() if iter_best_x is not None else None,
                "iter_best_val": iter_best_val,
                "global_best_x": best_x.copy(),
                "global_best_val": best_val,
            })
            x_best_for_grad = iter_best_x.copy() if iter_best_x is not None else None
            gd_out = gradient_descent_steps(
                x_best_for_grad,
                grad_fn=gradient_rastrigin5_no_const,
                N=level+1,
                bounds=None,  # uses [-pi*i, 4pi*i] if None
                eta_fn=None,  # uses eta(m)=1/m^2 by default
                f=rastrigin5_no_const,  # optional; include if you want f tracked
                log_path="logs/gd_steps.log",  # optional
                m=m
            )

            x_refined = gd_out["x"]
            m = gd_out["m"]

            if rastrigin5_no_const(x_refined) < best_val:
                best_val = rastrigin5_no_const(x_refined)
                best_x = x_refined.copy()

                optimal_cube, ok = insert_cube_from_point(
                    frontier=frontier,
                    x=best_x,
                    value_at_x=best_val,
                    level=level,
                    f=rastrigin5_no_const,  # optional but recommended for tighter pruning
                    L_per_dim=L_per_dim/math.sqrt(level),
                )
                msg = (
                    f"{datetime.now().isoformat()} | level={level} | GRAD | "
                    f"best_val={best_val:.6f} | "
                    f"optimal_point={best_x}"
                )
                log_line(msg)
                # msg = (
                #     f"{datetime.now().isoformat()} | level={level} | REPLACED | "
                #     f"best_val={best_val:.6f} | "
                #     f"optimal_point={best_x}"                )
                # log_line(msg)

        # Final line
        log_line(f"{datetime.now().isoformat()} | FINAL | SAMP | best_val={best_val:.6f} | active={len(frontier)}")

        if not os.path.exists("plots/"):
            os.mkdir("plots")
        plot_for_paper(activeCubes, xlabel="Segment (n)", ylabel="Active Cubes", title="",
                       yscale="log", positive_floor=1e-12, save="plots/activeCubes.png")
        plot_for_paper(accumulatedRegret, xlabel="Segment (n)", ylabel="Accumulated Regret", title="",
                       yscale="log", positive_floor=1e-12, save="plots/accumulatedRegret.png")

        # plot_for_paper(activeCubes, xlabel="Segment (n)", ylabel="Active Cubes", title="", save="plots/activeCubes.png",
        #                show_points=False)
        # plot_for_paper(accumulatedRegret, xlabel="Segment (n)", ylabel="Accumulated Regret", title="", save="plots/accumulatedRegret.png",
        #                show_points=False, yscale="log")

        return {
            "best_x": best_x,
            "best_val": best_val,
            "history": history,
            "frontier": frontier,  # active cubes only; pruned ones never appear again
        }

    finally:
        if log_fp is not None:
            try:
                log_fp.flush()
                if fsync:
                    os.fsync(log_fp.fileno())
            finally:
                log_fp.close()


# ---------------------------
# Example usage (uncomment):
# ---------------------------
res = incremental_dyadic_sampling_pruned(
    rastrigin5_no_const,
    max_levels=150,
    log_path="logs/sampler_run_normalized.log",  # file will be appended to; folder is created if missing
    fsync=False                       # set True for extra safety (slower)
)
print("Best value:", res["best_val"])
print("Active cubes at end:", len(res["frontier"]))
