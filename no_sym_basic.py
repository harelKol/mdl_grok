#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt


# =========================
# Settings (edit these)
# =========================
N = 500
alpha = 4.85
n_train = int(N * alpha)
STEPS = 2500
LR = N / 50
SEED = 5345

LOSS_NORMALIZATION = "mean"   # "mean" or "sum"


def make_teacher(N, rng):
    w = rng.normal(size=N)
    w *= np.sqrt(N) / (np.linalg.norm(w) + 1e-12)  # enforce ||w||^2 = N
    return w


def forward_a(X, w, N):
    return (X @ w) / np.sqrt(N)


def train_loss(X, w, y, N, norm_fac):
    a = forward_a(X, w, N)
    e = a**2 - y
    # L = norm_fac * sum 0.5 e^2
    return 0.5 * norm_fac * float(np.sum(e**2))


def population_loss(w, w_star, N):
    """
    Analytic population loss:
      L_pop(w) = 1/2 E[(a^2 - b^2)^2]
              = 1/2 (3γ^2 + 3 - 2γ - 4R^2)
    with γ = ||w||^2/N, R = (w·w*)/N, and ||w*||^2 = N so γ*=1.
    """
    gamma = float(np.dot(w, w) / N)
    R = float(np.dot(w, w_star) / N)
    return 0.5 * (3.0 * gamma**2 + 3.0 - 2.0 * gamma - 4.0 * R**2)


def grad_loss(X, w, y, N, norm_fac):
    a = forward_a(X, w, N)
    e = a**2 - y
    # grad = (2*norm_fac/sqrt(N)) X^T (e*a)
    return (2.0 * norm_fac / np.sqrt(N)) * (X.T @ (e * a))


def abs_cos(u, v):
    nu = np.linalg.norm(u)
    nv = np.linalg.norm(v)
    if nu == 0.0 or nv == 0.0:
        return 0.0
    return float(abs(np.dot(u, v)) / (nu * nv))


def main():
    rng = np.random.default_rng(SEED)

    # Train data
    X = rng.normal(size=(n_train, N))
    w_star = make_teacher(N, rng)
    y = forward_a(X, w_star, N) ** 2

    # Init student
    w = rng.normal(size=N)

    if LOSS_NORMALIZATION == "mean":
        norm_fac = 1.0 / n_train
    elif LOSS_NORMALIZATION == "sum":
        norm_fac = 1.0
    else:
        raise ValueError("LOSS_NORMALIZATION must be 'mean' or 'sum'")

    # Logs
    steps = np.arange(STEPS + 1)
    train_losses = np.zeros(STEPS + 1)
    test_losses = np.zeros(STEPS + 1)
    R_hist = np.zeros(STEPS + 1)  # R = (w·w*)/N

    def record(step, w):
        train_losses[step] = train_loss(X, w, y, N, norm_fac)
        test_losses[step] = population_loss(w, w_star, N)
        R_hist[step] = float(np.dot(w, w_star) / N)

    # initial
    record(0, w)

    # GD loop
    for step in range(1, STEPS + 1):
        g = grad_loss(X, w, y, N, norm_fac)
        w = w - LR * g
        record(step, w)

    # ========= Plot: train/test losses =========
    plt.figure(figsize=(11, 4))
    plt.plot(steps, train_losses, linewidth=2, label="train loss")
    plt.plot(steps, test_losses, linewidth=2, label="population (test) loss (analytic)")
    plt.xlabel("GD step")
    plt.ylabel("loss")
    plt.title("Train and population test loss vs time")
    plt.legend()
    plt.tight_layout()

    # ========= Plot: R =========
    plt.figure(figsize=(11, 4))
    plt.plot(steps, R_hist, linewidth=2, label=r"$R=\frac{w\cdot w_\star}{N}$")
    plt.xlabel("GD step")
    plt.ylabel("R")
    plt.title("Student–teacher overlap vs time")
    plt.legend()
    plt.tight_layout()

    plt.show()

    print("Final train loss:", float(train_losses[-1]))
    print("Final pop  loss:", float(test_losses[-1]))
    print("Final R:", float(R_hist[-1]))


if __name__ == "__main__":
    main()