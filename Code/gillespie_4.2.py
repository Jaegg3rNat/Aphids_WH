# -*- coding: utf-8 -*-
"""
Gillespie simulation of the modified host-parasitoid-hyperparasitoid model.
ALL TIMES ARE IN DAYS.

State: (A, M, P, H) = aphids, parasitised aphids/mummies, primary parasitoids,
hyperparasitoids.

Reactions (propensities)
    R1  A -> A + A          r*A
    R2  A + A -> A          r*A*(A-1)/K
    R3  A + P -> M + P      gamma*A*P
    R4  M -> P              beta_M*M / (1 + alpha*H)
    R5  M -> H              alpha*beta_M*H*M / (1 + alpha*H)
    R6  P -> 0              beta_P_eff*P
    R7  H -> 0              beta_H_eff*H

Honeydew:  1/beta_eff = 1/beta + eps      (eps in days)

Sweep (two axes):  eps  x  f_a      at FIXED kappa
    gamma = f_a * BIOLOGICAL_GAMMA              (f_a = 1: reference cage)
    alpha = kappa * W * gamma                   (alpha ~ gamma_H * W, gamma_H = kappa*gamma)
so environmental complexity (f_a) moves gamma and alpha together.
rho = r*alpha/gamma = kappa*r*W is constant along the sweep.

Outcomes at t = tmax (labelled as the ODE fixed points):
    0 E0 overexploitation : A == 0
    1 E1 outbreak         : A > 0, M == 0, P == 0
    2 E2 partial coexist. : A > 0, (M > 0 or P > 0), H == 0
    3 E3 full coexistence : A > 0, (M > 0 or P > 0), H > 0

Examples
    python gillespie_4.py --kappa 1 --runs 2000
    python gillespie_4.py --kappa 0.5 --n-eps 8 --out Sweep_kappa0.5
    python gillespie_4.py --start 0 --stop 35          # one eps row (cluster slice)
    python gillespie_4.py --primary-only               # webs without hyperparasitoids
"""
import argparse
import os
import time

import h5py
import numpy as np
from tqdm import tqdm

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:  # pure-python fallback (much slower)
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def deco(f):
            return f
        return deco


# =============================================================================
# Biological parameters (days)
# =============================================================================
r = 0.28                    # aphid net growth rate (d^-1)   [0.345 alternative]
K = 3500                    # aphid carrying capacity
beta_M = 1 / 10             # parasitised aphid -> adult emergence (d^-1); 1/14 alternative

LIFE_P0 = 1.0               # adult primary parasitoid lifespan at eps = 0 (d)
LIFE_H0 = 2.0               # adult hyperparasitoid lifespan at eps = 0 (d)
BETA_P0 = 1.0 / LIFE_P0
BETA_H0 = 1.0 / LIFE_H0

BIOLOGICAL_GAMMA = 5.2e-5 * 24   # attack rate per wasp per aphid (d^-1), reference f_a = 1
W_WINDOW = 6.0                     # hyperparasitoid attack window, days 3-9 (d)

GAMMA_CRITICAL = BETA_P0 / K       # critical attack rate at eps = 0 (reporting only)

kappa = 10

tmax = 16 * 7 *2                     # 16 weeks, in days
t_grid = np.linspace(0, tmax, 500)

model = 'mix'

if model == "cabbage":
    A0, M0, P0, H0 = 3500, 114, 70, 0
else : A0, M0, P0, H0 = 2485, 92, 44, 7


# =============================================================================
# Analytical helpers (deterministic model, see analytical section)
# =============================================================================
def effective_betas(eps):
    """Honeydew: 1/beta_eff = 1/beta + eps."""
    return 1.0 / (LIFE_P0 + eps), 1.0 / (LIFE_H0 + eps)


def alpha_from_gamma(gamma, kappa, W=W_WINDOW):
    """alpha ~ gamma_H * W with gamma_H = kappa * gamma."""
    return kappa * W * gamma


def alpha_critical(gamma, eps):
    """Hyperparasitoid invasion threshold of E2: alpha_c = c5_c / K,
    c5_c = c1^2 c4 / (c3 (c1 - c3)).  inf if primaries cannot persist."""
    bP, bH = effective_betas(eps)
    c1, c3, c4 = gamma * K / r, bP / r, bH / r
    if c1 <= c3:
        return np.inf
    return (c1 ** 2 * c4 / (c3 * (c1 - c3))) / K


def c1_hopf(eps):
    """Hopf point of E2: E2 is cyclic (unstable) for c1 > c1_hopf."""
    bP, _ = effective_betas(eps)
    c2, c3 = beta_M / r, bP / r
    s = c2 + c3
    B = s * s + c2 * c3
    return (B + np.sqrt(B * B + 4 * c2 * c3 * s)) / (2 * c2)


# =============================================================================
# Core simulation (numba-compiled if available)
# =============================================================================
@njit(cache=True)
def classify(A, M, P, H, K,
             aphid_threshold=0.6,
             parasitoid_threshold=0.01):

    # 0: Total extinction
    if A == 0:
        return 0

    # 1: Overexploitation / aphid recovery
    # Aphids recover close to carrying capacity
    # while primary parasitoids become depleted.
    if (A/K >= aphid_threshold and
        P/K <= parasitoid_threshold):
        return 1

    # 2: Primary parasitoid dominated
    if H == 0:
        return 2

    # 3: Coexistence
    return 3



@njit(cache=True)
def gillespie_run(A, M, P, H, tmax, t_grid, r, K, gamma, beta_M, bP, bH, alpha):
    """One exact trajectory, recorded on t_grid (state held between events).
    Returns array (4, nt): A, M, P, H."""
    nt = t_grid.size
    out = np.zeros((4, nt))
    t = 0.0
    k = 0
    while k < nt:
        den = 1.0 + alpha * H
        a1 = r * A
        a2 = r * A * (A - 1) / K
        a3 = gamma * A * P
        a4 = beta_M * M / den
        a5 = alpha * beta_M * H * M / den
        a6 = bP * P
        a7 = bH * H
        a0 = a1 + a2 + a3 + a4 + a5 + a6 + a7

        if a0 <= 0.0:
            t_next = np.inf
        else:
            t_next = t - np.log(1.0 - np.random.random()) / a0

        while k < nt and t_grid[k] < t_next:
            out[0, k] = A
            out[1, k] = M
            out[2, k] = P
            out[3, k] = H
            k += 1
        if k >= nt:
            break

        t = t_next
        u = np.random.random() * a0
        c = a1
        if u < c:
            A += 1
        else:
            c += a2
            if u < c:
                A -= 1
            else:
                c += a3
                if u < c:
                    A -= 1
                    M += 1
                else:
                    c += a4
                    if u < c:
                        M -= 1
                        P += 1
                    else:
                        c += a5
                        if u < c:
                            M -= 1
                            H += 1
                        else:
                            c += a6
                            if u < c:
                                P -= 1
                            else:
                                H -= 1
    return out


@njit(cache=True)
def ensemble(n_runs, A0, M0, P0, H0, tmax, t_grid,
             r, K, gamma, beta_M, bP, bH, alpha, seed):
    np.random.seed(seed)
    nt = t_grid.size
    s1 = np.zeros((4, nt))
    s2 = np.zeros((4, nt))
    counts = np.zeros(4)
    for _ in range(n_runs):
        out = gillespie_run(A0, M0, P0, H0, tmax, t_grid,
                            r, K, gamma, beta_M, bP, bH, alpha)
        s1 += out
        s2 += out * out
        counts[classify(int(out[0, nt - 1]), int(out[1, nt - 1]),
                        int(out[2, nt - 1]), int(out[3, nt - 1]),K)] += 1
    return s1, s2, counts


def compute_data(gamma, alpha, eps, h0, n_runs, seed):
    """Ensemble at one (gamma, alpha, eps). Returns probs (p0..p3), mean, sem."""
    bP, bH = effective_betas(eps)

    s1, s2, counts = ensemble(n_runs, A0, M0, P0, h0, float(tmax), t_grid,
                              r, float(K), gamma, beta_M, bP, bH, alpha, seed)
    mean = s1 / n_runs
    var = np.maximum(s2 / n_runs - mean ** 2, 0.0)
    sem = np.sqrt(var / n_runs)
    return counts / n_runs, mean, sem


# =============================================================================
# I/O
# =============================================================================
def save_run_hdf5(filename, eps, f_a, gamma, alpha, kappa, alpha_c, c1_over_c1H,
                  mean_data, sem_data, probs, t_grid, params):
    file_dir = os.path.dirname(filename)
    if file_dir and not os.path.exists(file_dir):
        os.makedirs(file_dir)
    group_path = f"eps_{eps:.3f}/fa_{f_a:.4f}"
    with h5py.File(filename, "a") as f:
        grp = f.require_group(group_path)
        datasets = {"mean": mean_data, "sem": sem_data,
                    "probs": np.array(probs), "t_grid": t_grid}
        for key, data in {**datasets, **params}.items():
            if key in grp:
                del grp[key]
            grp.create_dataset(key, data=data)
        grp.attrs["eps"] = eps
        grp.attrs["f_a"] = f_a
        grp.attrs["gamma"] = gamma
        grp.attrs["gamma_bio"] = BIOLOGICAL_GAMMA
        grp.attrs["alpha"] = alpha
        grp.attrs["kappa"] = kappa
        grp.attrs["alpha_c"] = alpha_c
        grp.attrs["c1_over_c1H"] = c1_over_c1H


# =============================================================================
# Main: sweep eps x f_a at fixed kappa
# =============================================================================
def build_grid(args):
    eps_values = np.linspace(0.0, args.eps_max, args.n_eps)
    below = np.geomspace(args.fa_min, 1.0, args.n_fa_below, endpoint=False)
    above = np.geomspace(1.0, args.fa_max, args.n_fa_above)   # includes f_a = 1
    fa_values = np.concatenate([below, above])
    return eps_values, fa_values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kappa", type=float, default=kappa,
                    help="gamma_H / gamma (fixed): hyperparasitoid vs primary efficiency")
    ap.add_argument("--W", type=float, default=W_WINDOW, help="hyperparasitoid attack window (days)")
    ap.add_argument("--eps-max", type=float, default=250 / 24, help="max honeydew delay (days)")
    ap.add_argument("--n-eps", type=int, default=10)
    ap.add_argument("--fa-min", type=float, default=0.05, help="smallest f_a (below the reference)")
    ap.add_argument("--fa-max", type=float, default=2, help="largest f_a (above the reference)")
    ap.add_argument("--n-fa-below", type=int, default=5, help="log-spaced points in [fa_min, 1)")
    ap.add_argument("--n-fa-above", type=int, default=5, help="log-spaced points in [1, fa_max]")
    ap.add_argument("--runs", type=int, default=100, help="replicates per grid point")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--start", type=int, default=0, help="first flat grid index (cluster slicing)")
    ap.add_argument("--stop", type=int, default=None, help="last flat grid index (exclusive)")
    ap.add_argument("--primary-only", action="store_true",
                    help="webs without hyperparasitoids (H0 = 0, alpha = 0)")
    ap.add_argument("--out", type=str, default="Phase_Diagram_eps_fa")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    if not HAVE_NUMBA:
        print("WARNING: numba not found, running in pure Python (slow). pip install numba")

    eps_values, fa_values = build_grid(args)
    n_eps, n_fa = len(eps_values), len(fa_values)
    n_total = n_eps * n_fa
    stop = n_total if args.stop is None else min(args.stop, n_total)


    print(f"gamma_bio = {BIOLOGICAL_GAMMA:.3e} d^-1  ")
    print(f"kappa = {args.kappa}, W = {args.W} d")
    print(f"eps: {n_eps} values in [0, {args.eps_max:.2f}] d ;  f_a: {n_fa} values in [{fa_values[0]:.3f}, {fa_values[-1]:.2f}]")
    print(f"grid points {args.start}..{stop - 1} of {n_total}, {args.runs} runs each, H0 = {H0}")

    params = {"A0": A0, "M0": M0, "P0": P0, "H0": H0, "r": r, "K": K, "beta_M": beta_M,
              "tmax": tmax, "n_runs": args.runs, "W": args.W}
    os.makedirs(args.out, exist_ok=True)
    tag = f"{args.start}_{stop}"
    filepath = os.path.join(args.out, f"{model}data_{tag}.h5")   # one file per slice: no write conflicts

    rows = []
    t0 = time.time()
    for k in tqdm(range(args.start, stop)):
        eps = float(eps_values[k // n_fa])
        f_a = float(fa_values[k % n_fa])
        gamma = f_a * BIOLOGICAL_GAMMA
        alpha = alpha_from_gamma(gamma, args.kappa, args.W)

        alpha_c = alpha_critical(gamma, eps)
        c1_over_c1H = (gamma * K / r) / c1_hopf(eps)
        gamma_over_gc = gamma / (effective_betas(eps)[0] / K)   # gamma / gamma_c(eps)

        probs, mean, sem = compute_data(gamma, alpha, eps, H0, args.runs,
                                        seed=args.seed * 100003 + k)
        rows.append([eps, f_a, gamma, gamma_over_gc, alpha,
                     alpha / alpha_c if np.isfinite(alpha_c) else np.nan,
                     c1_over_c1H, *probs])
        if not args.no_save:
            save_run_hdf5(filepath, eps, f_a, gamma, alpha, args.kappa, alpha_c, c1_over_c1H,
                          mean, sem, probs, t_grid, params)
    print(f"done in {time.time() - t0:.1f} s")

    # columns: eps, f_a, gamma, gamma/gamma_c(eps), alpha, alpha/alpha_c, c1/c1_Hopf, p0..p3
    if not args.no_save:
        csv = os.path.join(args.out, f"summary_{tag}.csv")
        np.savetxt(csv, np.array(rows), delimiter=",", comments="",
                   header="eps,f_a,gamma,gamma_over_gc,alpha,alpha_over_alpha_c,c1_over_c1H,"
                          "p0_E0,p1_E1,p2_E2,p3_E3")
        print("saved", filepath, "and", csv)


if __name__ == "__main__":
    main()