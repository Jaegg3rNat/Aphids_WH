# -*- coding: utf-8 -*-
"""
Gillespie simulation of the modified host-parasitoid-hyperparasitoid model
with a separate compartment for hyperparasitised mummies.
ALL TIMES ARE IN DAYS.

State: (A, M, I, P, H) = aphids, mummies carrying a primary parasitoid,
hyperparasitised mummies, primary parasitoids, hyperparasitoids.

Reactions (propensities)
    R1  A -> A + A          r*A
    R2  A + A -> A          r*A*(A-1)/K
    R3  A + P -> M + P      gamma*A*P
    R4  M -> P              beta_W*M                 (mummy development completes)
    R5  M + H -> I + H      gamma_H*M*H              (hyperparasitism)
    R6  I -> H              beta_M*I                 (hyperparasitoid emerges)
    R7  P -> 0              beta_P_eff*P
    R8  H -> 0              beta_H_eff*H

Mummy-stage approximation (one compartment, exponential residence times):
    beta_W  = 1 / T_DEV                  T_DEV = 16 d   (mummy development time)
    beta_M  = 1 / (T_DEV - T_A)          T_A = 6 d      (centre of the 3-9 d window)
    gamma_H = kappa * gamma              hyperparasitism rate (kappa: relative efficiency)

Honeydew:  1/beta_eff = 1/beta + eps      (eps in days)

Sweep (two axes):  eps  x  f_a      at FIXED kappa
    gamma = f_a * BIOLOGICAL_GAMMA              (f_a = 1: reference cage)
    gamma_H = kappa * gamma
so environmental complexity (f_a) moves gamma and gamma_H together.

Outcomes at t = tmax (labelled as the ODE fixed points).
"Hypers present" means H > 0 or I > 0 (a hyperparasitised mummy will still
release a hyperparasitoid).
    0 E0 overexploitation : A == 0
    1 E1 outbreak         : A/K >= aphid_threshold and P/K <= parasitoid_threshold
    2 E2 partial coexist. : otherwise, hypers absent (H == 0 and I == 0)
    3 E3 full coexistence : otherwise, hypers present (H > 0 or I > 0)

Saved time series ("mean", "sem") have rows ordered (A, M, I, P, H).

Examples
    python gillespie_4_3.py --kappa 1 --runs 2000
    python gillespie_4_3.py --kappa 0.5 --n-eps 8 --out Sweep_kappa0.5
    python gillespie_4_3.py --start 0 --stop 35          # one eps row (cluster slice)
    python gillespie_4_3.py --primary-only               # webs without hyperparasitoids
"""
import argparse
import os, sys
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
r = 0.28                   # aphid net growth rate (d^-1)   [0.345 alternative]
K = 3500                    # aphid carrying capacity

T_DEV = 16.0               # mummy development time, parasitisation -> emergence (d)
T_A = 6.0                 # centre of the hyperparasitoid window (d)
beta_W = 1.0 / T_DEV        # M -> P (d^-1)
beta_M = 1.0 / (T_DEV - T_A)  # I -> H (d^-1): remaining development time of an attacked mummy

LIFE_P0 = 1.0              # adult primary parasitoid lifespan at eps = 0 (d)
LIFE_H0 = 1.5            # adult hyperparasitoid lifespan at eps = 0 (d)
BETA_P0 = 1.0 / LIFE_P0
BETA_H0 = 1.0 / LIFE_H0

BIOLOGICAL_GAMMA = 1.81e-3#1.0*5.2e-5 * 24   # attack rate per wasp per aphid (d^-1), reference f_a = 1

GAMMA_CRITICAL = BETA_P0 / K       # critical attack rate at eps = 0 (reporting only)

kappa =  0.75

tmax = 22 * 7                    # 16 weeks, in days
t_grid = np.linspace(0, tmax, 500)

model = 'mix'

if model == "cabbage":
    A0, M0, P0, H0 ,I0= 3511, 114, 70, 0, 0
else : A0, M0, P0, H0 ,I0  = 2514, 123, 65, 11, 0
                              # no hyperparasitised mummies at the start


# =============================================================================
# Analytical helpers (deterministic model, see analytical section)
# =============================================================================
def effective_betas(eps):
    """Honeydew: 1/beta_eff = 1/beta + eps."""
    return 1.0 / (LIFE_P0 * eps), 1.0 / (LIFE_H0 * eps)


def gamma_H_critical(gamma, eps):
    """Hyperparasitoid invasion threshold of E2 (existence of E3):
    gamma_H_c = r c5_c / K,  c5_c = c1^2 c2 c4 / (c3 (c1 - c3)),
    i.e. gamma_H_c = gamma^2 K beta_W beta_H / (r beta_P (gamma K - beta_P)).
    inf if primaries cannot persist."""
    bP, bH = effective_betas(eps)
    c1, c2, c3, c4 = gamma * K / r, beta_W / r, bP / r, bH / r
    if c1 <= c3:
        return np.inf
    return r * (c1 ** 2 * c2 * c4 / (c3 * (c1 - c3))) / K


def c1_hopf(eps):
    """Hopf point of E2: E2 is cyclic (unstable) for c1 > c1_hopf.
    Depends on the mummy development rate beta_W (c2 = beta_W / r)."""
    bP, _ = effective_betas(eps)
    c2, c3 = beta_W / r, bP / r
    s = c2 + c3
    B = s * s + c2 * c3
    return (B + np.sqrt(B * B + 4 * c2 * c3 * s)) / (2 * c2)


# =============================================================================
# Core simulation (numba-compiled if available)
# =============================================================================
@njit(cache=True)
def classify(A, M, I, P, H, K):
    if A == 0:
        return 0                      # E0: aphids extinct
    if M == 0 and P == 0:
        return 1                      # E1: aphids, no primaries and no mummies left
    if H > 0 or I > 0:
        return 3                      # E3: hypers present (free or in mummies)
    return 2


    # 1: Overexploitation / aphid recovery
    # Aphids recover close to carrying capacity
    # while primary parasitoids become depleted.
    # if (A/K >= aphid_threshold and
    #     P/K <= parasitoid_threshold):
    # elif (M == 0 and P == 0) or (A/K >= aphid_threshold and P/K <= parasitoid_threshold):
    #     return 1
    #
    # # 2: Primary parasitoid dominated
    # # No free hyperparasitoids and no hyperparasitised mummies left to emerge.
    # elif H == 0 and I == 0:
    #     return 2

    # # 3: Coexistence
    # else:
    #     return 3



@njit(cache=True)
def gillespie_run(A, M, I, P, H, tmax, t_grid, r, K, gamma, gamma_H,
                  beta_W, beta_M, bP, bH):
    """One exact trajectory, recorded on t_grid (state held between events).
    Returns array (5, nt): A, M, I, P, H."""
    nt = t_grid.size
    out = np.zeros((5, nt))
    t = 0.0
    k = 0
    while k < nt:
        a1 = r * A
        a2 = r * A * (A - 1) / K
        a3 = gamma * A * P
        a4 = beta_W * M
        a5 = gamma_H * M * H
        a6 = beta_M * I
        a7 = bP * P
        a8 = bH * H
        a0 = a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8

        if a0 <= 0.0:
            t_next = np.inf
        else:
            t_next = t - np.log(1.0 - np.random.random()) / a0

        while k < nt and t_grid[k] < t_next:
            out[0, k] = A
            out[1, k] = M
            out[2, k] = I
            out[3, k] = P
            out[4, k] = H
            k += 1
        if k >= nt:
            break

        t = t_next
        u = np.random.random() * a0
        c = a1
        if u < c:                       # R1 aphid birth
            A += 1
            continue
        c += a2
        if u < c:                       # R2 aphid competition
            A -= 1
            continue
        c += a3
        if u < c:                       # R3 parasitism
            A -= 1
            M += 1
            continue
        c += a4
        if u < c:                       # R4 M -> P
            M -= 1
            P += 1
            continue
        c += a5
        if u < c:                       # R5 M + H -> I + H
            M -= 1
            I += 1
            continue
        c += a6
        if u < c:                       # R6 I -> H
            I -= 1
            H += 1
            continue
        c += a7
        if u < c:                       # R7 death of P
            P -= 1
            continue
        H -= 1                          # R8 death of H
    return out


@njit(cache=True)
def ensemble(n_runs, A0, M0, I0, P0, H0, tmax, t_grid,
             r, K, gamma, gamma_H, beta_W, beta_M, bP, bH, seed):
    np.random.seed(seed)
    nt = t_grid.size
    s1 = np.zeros((5, nt))
    s2 = np.zeros((5, nt))
    counts = np.zeros(4)
    for _ in range(n_runs):
        out = gillespie_run(A0, M0, I0, P0, H0, tmax, t_grid,
                            r, K, gamma, gamma_H, beta_W, beta_M, bP, bH)
        s1 += out
        s2 += out * out
        counts[classify(int(out[0, nt - 1]), int(out[1, nt - 1]),
                        int(out[2, nt - 1]), int(out[3, nt - 1]),
                        int(out[4, nt - 1]), K)] += 1
    return s1, s2, counts


def compute_data(gamma, gamma_H, eps, h0, n_runs, seed):
    """Ensemble at one (gamma, gamma_H, eps). Returns probs (p0..p3), mean, sem."""
    bP, bH = effective_betas(eps)
    s1, s2, counts = ensemble(n_runs, A0, M0, I0, P0, h0, float(tmax), t_grid,
                              r, float(K), gamma, gamma_H, beta_W, beta_M, bP, bH, seed)
    mean = s1 / n_runs
    var = np.maximum(s2 / n_runs - mean ** 2, 0.0)
    sem = np.sqrt(var / n_runs)
    return counts / n_runs, mean, sem


# =============================================================================
# I/O
# =============================================================================
def save_run_hdf5(filename, eps, f_a, gamma, gamma_H, kappa,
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
        grp.attrs["gamma_H"] = gamma_H
        grp.attrs["kappa"] = kappa
        grp.attrs["state_order"] = "A,M,I,P,H"


# =============================================================================
# Main: sweep eps x f_a at fixed kappa
# =============================================================================
def build_grid(args):
    eps_values = np.linspace(1, args.eps_max, args.n_eps)
    fa_values = np.linspace(0.05, args.fa_max, args.n_fa)  #
    return eps_values, fa_values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kappa", type=float, default=kappa,
                    help="gamma_H / gamma (fixed): hyperparasitoid vs primary efficiency")
    ap.add_argument("--eps-max", type=float, default=8, help="max honeydew delay (days)")
    ap.add_argument("--n-eps", type=int, default=40)
    ap.add_argument("--fa-max", type=float, default=2.4, help="max fa multiplier (days)")
    ap.add_argument("--n-fa", type=int, default=60)

    ap.add_argument("--runs", type=int, default=2000, help="replicates per grid point")
    ap.add_argument("--seed", type=int, default=63)
    ap.add_argument("--start", type=int, default=0, help="first flat grid index (cluster slicing)")
    ap.add_argument("--stop", type=int, default=None, help="last flat grid index (exclusive)")
    ap.add_argument("--primary-only", action="store_true",
                    help="webs without hyperparasitoids (H0 = 0, kappa = 0)")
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
    print(f"kappa = {args.kappa}, beta_W = {beta_W:.4f} d^-1, beta_M = {beta_M:.4f} d^-1")
    print(f"eps: {n_eps} values in [{eps_values[0]}, {args.eps_max:.2f}] d ;  f_a: {n_fa} values in [{fa_values[0]:.3f}, {fa_values[-1]:.2f}]")
    print(f"grid points {args.start}..{stop - 1} of {n_total}, {args.runs} runs each, H0 = {H0}")

    params = {"A0": A0, "M0": M0, "I0": I0, "P0": P0, "H0": H0, "r": r, "K": K,
              "beta_W": beta_W, "beta_M": beta_M, "T_dev": T_DEV, "t_a": T_A,
              "tmax": tmax, "n_runs": args.runs}
    os.makedirs(args.out, exist_ok=True)
    tag = f"{args.start}_{stop}"
    filepath = os.path.join(args.out, f"{kappa}_{model}data_{tag}_V2.h5")   # one file per slice: no write conflicts

    rows = []
    t0 = time.time()
    for k in tqdm(range(args.start, stop)):
        eps = float(eps_values[k // n_fa])
        f_a = float(fa_values[k % n_fa])
        gamma =  BIOLOGICAL_GAMMA* f_a
        gamma_H = args.kappa * gamma

        probs, mean, sem = compute_data(gamma, gamma_H, eps, H0, args.runs,
                                        seed=args.seed * 100003 + k)
        rows.append([eps, f_a, gamma, gamma_H,
                      *probs])
        if not args.no_save:
            save_run_hdf5(filepath, eps, f_a, gamma, gamma_H, args.kappa,
                          mean, sem, probs, t_grid, params)
    print(f"done in {time.time() - t0:.1f} s")


    if not args.no_save:
        csv = os.path.join(args.out, f"summary_{tag}.csv")
        np.savetxt(csv, np.array(rows), delimiter=",", comments="",
                   header="eps,f_a,gamma,gamma_H"
                          "p0_E0,p1_E1,p2_E2,p3_E3")
        print("saved", filepath, "and", csv)


if __name__ == "__main__":
    main()