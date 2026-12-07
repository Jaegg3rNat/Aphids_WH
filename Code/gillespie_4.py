# -*- coding: utf-8 -*-
"""
Gillespie simulation of the MODIFIED host-parasitoid-hyperparasitoid model.

State: (A, M, P, H) = aphids, mummies, primary parasitoids, hyperparasitoids.

Reactions (propensities)
    R1  A -> A + A          r*A
    R2  A + A -> A          r*A*(A-1)/K                 (eta = r/K)
    R3  A + P -> M + P      gamma*A*P
    R4  M -> P              beta_M*M / (1 + alpha*H)
    R5  M -> H              alpha*beta_M*H*M / (1 + alpha*H)
    R6  P -> 0              beta_P_eff*P
    R7  H -> 0              beta_H_eff*H

R4 + R5 = beta_M*M: every mummy yields exactly one adult; the adult is a
hyperparasitoid with probability alpha*H/(1+alpha*H).

Honeydew:  1/beta_eff = 1/beta + eps   (eps = extra mean survival time).

Sweep: alpha (in units of a reference critical value) at FIXED eps and FIXED gamma.

Outcomes (labelled as the ODE fixed points), evaluated at t = tmax:
    0  E0  overexploitation : A == 0
    1  E1  outbreak         : A > 0, M == 0, P == 0
    2  E2  partial coexist. : A > 0, (M > 0 or P > 0), H == 0
    3  E3  full coexistence : A > 0, (M > 0 or P > 0), H > 0

Usage examples
    python gillespie_3.py --eps 0 --runs 2000
    python gillespie_3.py --eps 50 --gamma-frac 0.5 --n-alpha 80 --rho-max 8
    python gillespie_3.py --eps 0 --start 0 --stop 20      # slice for a cluster job
"""
import argparse
import os ,sys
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
# Biological parameters (values taken from the previous gillespie_2.py)
# =============================================================================
r = 0.345            # aphid net growth rate
K = 3500             # aphid carrying capacity
beta_M = 1 / 16       # mummy emergence rate (1 / development time)

LIFE_P0 = 1.0        # baseline mean lifetime of primary parasitoids (eps = 0)
LIFE_H0 = 2.0        # baseline mean lifetime of hyperparasitoids   (eps = 0)
BETA_P0 = 1.0 / LIFE_P0
BETA_H0 = 1.0 / LIFE_H0


GAMMA_CRITICAL = BETA_P0 / K    # analytical equation for instability
BIOLOGICAL_GAMMA = 1.15e-4 * 24 # in days

tmax = 16 * 7                      # same time unit as the old script
t_grid = np.linspace(0, tmax, 500)

model = 'cabbage'

if model == "cabbage":
    A0, M0, P0, H0 = 3500, 114, 70, 0
else : A0, M0, P0, H0 = 2485, 92, 44, 7


# =============================================================================
# Helpers
# =============================================================================
def effective_betas(eps):
    """Honeydew: 1/beta_eff = 1/beta + eps."""
    bP = 1.0 / (LIFE_P0 + eps)
    bH = 1.0 / (LIFE_H0 + eps)
    return bP, bH


def alpha_critical(gamma, eps):
    """
    Hyperparasitoid invasion threshold of E2 (existence of E3):
        c5_c = c1^2 c4 / (c3 (c1 - c3)),   alpha_c = c5_c / K
    with c1 = gamma K / r, c3 = bP_eff / r, c4 = bH_eff / r.
    Returns inf if the primary parasitoid cannot persist (c1 <= c3).
    """
    bP, bH = effective_betas(eps)
    c1, c3, c4 = gamma * K / r, bP / r, bH / r
    if c1 <= c3:
        return np.inf
    return (c1 ** 2 * c4 / (c3 * (c1 - c3))) / K


# =============================================================================
# Core simulation (numba-compiled if available)
# =============================================================================
@njit(cache=True)
def classify(A, M, P, H):
    if A == 0:
        return 0          # E0 overexploitation
    if M == 0 and P == 0:
        return 1          # E1 outbreak
    if H == 0:
        return 2          # E2 partial coexistence
    return 3              # E3 full coexistence


@njit(cache=True)
def gillespie_run(A, M, P, H, tmax, t_grid, r, K, gamma, beta_M, bP, bH, alpha):
    """
    One exact trajectory. The state is recorded on t_grid (zero-order hold:
    value of the state at each grid time). Returns array (4, nt): A, M, P, H.
    """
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

        # state is constant on [t, t_next): fill the grid points in it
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
                        int(out[2, nt - 1]), int(out[3, nt - 1]))] += 1
    return s1, s2, counts


def compute_data(alpha, gamma, eps, n_runs, seed):
    """Ensemble at one (alpha, gamma, eps). Returns probs, mean, sem."""
    bP, bH = effective_betas(eps)
    s1, s2, counts = ensemble(n_runs, A0, M0, P0, H0, float(tmax), t_grid,
                              r, float(K), gamma, beta_M, bP, bH, alpha, seed)
    mean = s1 / n_runs
    var = np.maximum(s2 / n_runs - mean ** 2, 0.0)
    sem = np.sqrt(var / n_runs)
    probs = counts / n_runs          # (p0, p1, p2, p3) <-> (E0, E1, E2, E3)
    return probs, mean, sem


# =============================================================================

# =============================================================================
def save_run_hdf5(filename, eps, gamma, alpha, rho, alpha_c,
                  mean_data, sem_data, probs, t_grid, params):
    file_dir = os.path.dirname(filename)
    if file_dir and not os.path.exists(file_dir):
        os.makedirs(file_dir)
    group_path = f"eps_{eps:.2f}/alpha_{alpha:.5f}"
    with h5py.File(filename, "a") as f:
        grp = f.require_group(group_path)
        datasets = {"mean": mean_data, "sem": sem_data,
                    "probs": np.array(probs), "t_grid": t_grid}
        for key, data in {**datasets, **params}.items():
            if key in grp:
                del grp[key]
            grp.create_dataset(key, data=data)
        grp.attrs["eps"] = eps
        grp.attrs["gamma"] = gamma
        grp.attrs["gamma_over_bio"] = gamma / (BIOLOGICAL_GAMMA)
        grp.attrs["alpha"] = alpha
        grp.attrs["rho"] = rho
        grp.attrs["alpha_c"] = alpha_c


# =============================================================================
# Main: sweep in alpha at fixed eps (and fixed gamma)
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, default=0.0, help="honeydew longevity delay (fixed)")
    ap.add_argument("--gamma-frac", type=float, default=1.0,
                    help="gamma in units of gamma_bio (fixed); 1.0 = biological estimate")
    ap.add_argument("--n-alpha", type=int, default=60, help="number of alpha values")
    ap.add_argument("--rho-max", type=float, default=6.0,
                    help="alpha runs over [0, rho_max] * alpha_ref, alpha_ref = alpha_c(gamma, eps=0)")
    ap.add_argument("--runs", type=int, default=2000, help="replicates per alpha")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--start", type=int, default=0, help="first alpha index (cluster slicing)")
    ap.add_argument("--stop", type=int, default=None, help="last alpha index (exclusive)")
    ap.add_argument("--out", type=str, default="Phase_Diagram_alpha_sweep")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    if not HAVE_NUMBA:
        print("WARNING: numba not found, running in pure Python (slow). pip install numba")

    eps = args.eps
    #
    gamma = args.gamma_frac * BIOLOGICAL_GAMMA

    alpha_ref = alpha_critical(gamma, 0.0)  # fixed reference -> same axis for every eps
    alpha_c_eps = alpha_critical(gamma, eps)  # actual threshold at this eps

    rho_values = np.linspace(0.0, args.rho_max, args.n_alpha)
    alpha_values = rho_values * alpha_ref

    print(f"eps = {eps}, gamma = {gamma:.3e} (frac: {args.gamma_frac:.2f}) | gamma_bio = {BIOLOGICAL_GAMMA:.3e}")
    print(f"alpha_ref (eps=0) = {alpha_ref:.4f};  alpha_c(eps={eps}) = {alpha_c_eps:.4f}")
    print(f"alpha in [0, {alpha_values[-1]:.4f}], {args.n_alpha} points, {args.runs} runs each")

    params = {"A0": A0, "M0": M0, "P0": P0, "H0": H0, "r": r, "K": K, "beta_M": beta_M,
              "tmax": tmax, "n_runs": args.runs, "gamma": gamma}
    filepath = os.path.join(args.out, f"eps_{eps:.2f}", "data.h5")

    stop = args.n_alpha if args.stop is None else args.stop
    rows = []
    t0 = time.time()
    for i in tqdm(range(args.start, stop)):
        alpha = float(alpha_values[i])
        probs, mean, sem = compute_data(alpha, gamma, eps, args.runs,
                                        seed=args.seed * 100003 + i)
        # Added gamma as the first column in the row data
        rows.append([gamma, rho_values[i], alpha, alpha / alpha_c_eps, *probs])
        if not args.no_save:
            save_run_hdf5(filepath, eps, gamma, alpha, rho_values[i], alpha_c_eps,
                          mean, sem, probs, t_grid, params)
    print(f"done in {time.time() - t0:.1f} s")

    # summary table: gamma, rho, alpha, alpha/alpha_c(eps), p0(E0), p1(E1), p2(E2), p3(E3)
    if not args.no_save:
        csv = os.path.join(args.out, f"eps_{eps:.2f}", f"summary_{args.start}_{stop}.csv")
        np.savetxt(csv, np.array(rows), delimiter=",",
                   header="gamma,rho,alpha,alpha_over_alpha_c,p0_E0,p1_E1,p2_E2,p3_E3", comments="")
        print("saved", filepath, "and", csv)


if __name__ == "__main__":
    main()