'''
 CODE VERSION _v4.00.00
 Delay-Gillespie model with a hyperparasitism window.

 Time unit: DAYS (the old script used hours).

 Model
 -----
 R1  aphid birth                 A -> A+1                      rate r*A
 R2  aphid competition           A -> A-1                      rate eta*A*(A-1),  eta = r/K
 R3  parasitism (Type II)        A -> A-1, new parasitised     rate P * a*A / (1 + a*h*A)
 R4  hyperparasitism (Type II)   one susceptible parasitised   rate H * aH*S / (1 + aH*hH*S)
                                 aphid becomes hyper-destined
 R5  P death                     P -> P-1                      rate P / L_P
 R6  H death                     H -> H-1                      rate H / L_H

 Scheduled (deterministic-delay) events for every parasitised aphid, created at time t_i:
   IN     t_i + 3   enters the hyperparasitism window  (S += 1)
   OUT    t_i + 9   leaves the window                  (S -= 1 if still susceptible)
   EMERGE t_i + 16  P += 1 if primary-destined, H += 1 if hyper-destined
 Releases: external additions of adult P / H at prescribed times.

 S = number of parasitised aphids aged 3-9 d that are NOT yet hyper-destined.
 Parasitised aphids neither reproduce nor compete.

 Between any two events the propensities are constant, so the algorithm is exact:
 draw tau ~ Exp(a0); if t+tau exceeds the next scheduled event, jump to that event,
 apply it and redraw (memorylessness).
'''
# -*- coding: utf-8 -*-

import json
import os
import random
import sys
from collections import deque

import h5py
import numpy as np
from tqdm import tqdm

INF = float("inf")

# =============================================================================
#  PARAMETERS  (all rates per DAY)
# =============================================================================
r = 0.345                 # aphid net growth rate [1/d]  (old: 0.345/24 per hour)
K = 3500                  # aphid carrying capacity
eta = r / K               # competition rate, so that K = r/eta

T_IN, T_OUT, T_EM = 3.0, 9.0, 16.0   # window entry / exit / emergence delay [d]

L_P = 5.0                 # P lifespan [d]
L_H0 = 9.0                # H lifespan [d] before the f_L factor
# L_H = L_H0 * f_L  (f_L from the command line)

# --- PLACEHOLDERS: replace with your founder-based values -------------------
A_FOUNDER = 100.0 * (1.0 / L_P) / K   # founder-based attack rate a [per aphid per wasp per d]  TODO
H_PRIMARY = 0.1           # handling time h  of P  [d]   TODO (h=0 -> mass action)
# hyperparasitoid uses the same saturating form: hH = h  (keeps rho = aH/a meaningful)
# -----------------------------------------------------------------------------

# Initial state
A0 = 2500
# Release schedule: (time [d], 'P' or 'H', number).   TODO: replace with the real schedule.
RELEASES = [(0.0, 'P', 60), (0.0, 'H', 7)]
# Optional parasitised aphids already present at t=0, given by their age in days (< 16).
INIT_PARASITISED_AGES = []          # e.g. [1.0]*30 + [4.0]*30 + [8.0]*30

TMAX = 16 * 7             # 16 weeks in days
N_GRID = 500
t_grid = np.linspace(0, TMAX, N_GRID)
N_RUNS = 100

# Output rows of the mean trajectory:
OBS = ["A", "Q_primary", "Q_hyper", "P", "H"]


# =============================================================================
#  SINGLE TRAJECTORY
# =============================================================================
def run_population(a, aH, f_L, rng):
    """
    One delay-Gillespie trajectory.
    Returns (traj, final) where traj has shape (5, N_GRID) sampled with
    sample-and-hold on t_grid, and final = (A, P, H, n_primary_pipeline, n_hyper_pipeline).
    """
    L_H = L_H0 * f_L
    h = H_PRIMARY
    hH = H_PRIMARY

    t = 0.0
    A, P, H = A0, 0, 0
    qin, qout, qem = deque(), deque(), deque()   # FIFO queues of (time, id): delays are fixed
    flag = {}            # id -> 0 primary-destined / 1 hyper-destined (all parasitised aphids)
    sus = []             # ids of susceptible aphids in the window (array for O(1) uniform pick)
    pos = {}             # id -> index in sus
    nid = 0
    nq = 0               # parasitised aphids in the pipeline
    nh = 0               # of which hyper-destined

    # ---- seed already-parasitised aphids (oldest first so the queues stay time-ordered)
    for age in sorted(INIT_PARASITISED_AGES, reverse=True):
        tp = -age
        k = nid; nid += 1; nq += 1; flag[k] = 0
        if tp + T_IN > 0:
            qin.append((tp + T_IN, k))
        elif tp + T_OUT > 0:
            pos[k] = len(sus); sus.append(k)
        if tp + T_OUT > 0:
            qout.append((tp + T_OUT, k))
        qem.append((tp + T_EM, k))

    rel = deque(sorted(RELEASES, key=lambda x: x[0]))

    traj = np.zeros((5, N_GRID))
    g = 0                # next grid index to fill

    while True:
        S = len(sus)
        a1 = r * A
        a2 = eta * A * (A - 1)
        a3 = P * a * A / (1.0 + a * h * A) if P > 0 else 0.0
        a4 = H * aH * S / (1.0 + aH * hH * S) if (H > 0 and S > 0) else 0.0
        a5 = P / L_P
        a6 = H / L_H
        a0 = a1 + a2 + a3 + a4 + a5 + a6

        tau = rng.expovariate(a0) if a0 > 0 else INF

        # next scheduled event
        ts, kind = INF, None
        if qin and qin[0][0] < ts:   ts, kind = qin[0][0], 'in'
        if qout and qout[0][0] < ts: ts, kind = qout[0][0], 'out'
        if qem and qem[0][0] < ts:   ts, kind = qem[0][0], 'em'
        if rel and rel[0][0] < ts:   ts, kind = rel[0][0], 'rel'

        t_next = min(t + tau, ts, TMAX)

        # sample-and-hold: state is constant on [t, t_next)
        while g < N_GRID and t_grid[g] < t_next:
            traj[:, g] = (A, nq - nh, nh, P, H)
            g += 1

        if t_next >= TMAX:
            t = TMAX
            break

        if t + tau < ts:
            # ---------------- stochastic reaction ----------------
            t += tau
            u = rng.random() * a0
            if u < a1:
                A += 1
            elif u < a1 + a2:
                A -= 1
            elif u < a1 + a2 + a3:                        # R3 parasitism
                A -= 1
                k = nid; nid += 1; nq += 1; flag[k] = 0
                qin.append((t + T_IN, k))
                qout.append((t + T_OUT, k))
                qem.append((t + T_EM, k))
            elif u < a1 + a2 + a3 + a4:                   # R4 hyperparasitism
                j = int(rng.random() * S)
                k = sus[j]
                last = sus.pop()
                if last != k:
                    sus[j] = last
                    pos[last] = j
                del pos[k]
                flag[k] = 1
                nh += 1
            elif u < a1 + a2 + a3 + a4 + a5:
                P -= 1
            else:
                H -= 1
        else:
            # ---------------- scheduled event ----------------
            t = ts
            if kind == 'in':
                _, k = qin.popleft()
                if flag[k] == 0:                          # always true: IN precedes any conversion
                    pos[k] = len(sus); sus.append(k)
            elif kind == 'out':
                _, k = qout.popleft()
                if k in pos:                              # still susceptible
                    j = pos.pop(k)
                    last = sus.pop()
                    if last != k:
                        sus[j] = last
                        pos[last] = j
            elif kind == 'em':
                _, k = qem.popleft()
                nq -= 1
                if flag.pop(k):
                    H += 1; nh -= 1
                else:
                    P += 1
            else:                                         # release
                _, sp, n = rel.popleft()
                if sp == 'P':
                    P += n
                else:
                    H += n

    # fill the rest of the grid with the final state
    while g < N_GRID:
        traj[:, g] = (A, nq - nh, nh, P, H)
        g += 1

    return traj, (A, P, H, nq - nh, nh)


# =============================================================================
#  OUTCOME CLASSIFICATION (evaluated at t = TMAX)
# =============================================================================
def classify(final):
    """0 overexploitation, 1 outbreak, 2 partial coexistence, 3 full coexistence."""
    A, P, H, nprim, nhyp = final
    if A == 0:
        return 0
    primary_alive = (P > 0) or (nprim > 0)
    hyper_alive = (H > 0) or (nhyp > 0)
    if not primary_alive:
        return 1      # no primary can ever appear again -> outbreak (H cannot persist alone)
    return 3 if hyper_alive else 2


def compute_data(a, aH, f_L, n_runs=N_RUNS, seed=None):
    rng = random.Random(seed)
    counts = np.zeros(4)
    all_runs = np.zeros((n_runs, 5, N_GRID))
    for n in tqdm(range(n_runs), leave=False):
        traj, final = run_population(a, aH, f_L, rng)
        all_runs[n] = traj
        counts[classify(final)] += 1

    mean_data = all_runs.mean(axis=0)
    sem_data = all_runs.std(axis=0) / np.sqrt(n_runs)
    p0, p1, p2, p3 = counts / n_runs
    # same return order as the old script: overexploit, partial, full, outbreak
    return p0, p2, p3, p1, mean_data, sem_data


# =============================================================================
#  I/O
# =============================================================================
def save_run_hdf5(filename, f_L, f_a, rho, mean_data, sem_data, probs, t_grid, params):
    file_dir = os.path.dirname(filename)
    if file_dir and not os.path.exists(file_dir):
        os.makedirs(file_dir)
    group_path = f"fL_{f_L:.2f}/rho_{rho:.2f}_fa_{f_a:.3f}"
    with h5py.File(filename, 'a') as f:
        grp = f.require_group(group_path)
        datasets = {
            "mean": mean_data,
            "sem": sem_data,
            "probs": np.array(probs),      # (p_overexploit, p_partial, p_full, p_outbreak)
            "t_grid": t_grid,
        }
        datasets.update(params)
        for key, data in datasets.items():
            if key in grp:
                del grp[key]
            grp.create_dataset(key, data=data)
        grp.attrs["observables"] = json.dumps(OBS)
    print(f"Successfully saved to {filename} at {group_path}")


# =============================================================================
#  MAIN:  python gillespie_4.py <f_L> <start_index> [rho=1.0]
# =============================================================================
if __name__ == "__main__":
    f_L = 1.05#float(sys.argv[1])                       # lifespan factor (replaces eps)
    start = 1#int(sys.argv[2])                       # first index of the f_a sweep
    rho = 1#float(sys.argv[3]) if len(sys.argv) > 3 else 1.0   # rho = aH / a

    f_a_values = np.linspace(0, 1.4, 140)          # attack-rate multiplier f_a

    params = {"A0": A0, "A_FOUNDER": A_FOUNDER, "h": H_PRIMARY, "hH": H_PRIMARY,
              "L_P": L_P, "L_H": L_H0 * f_L, "rho": rho, "r": r, "K": K,
              "releases": json.dumps(RELEASES),
              "init_parasitised_ages": json.dumps(INIT_PARASITISED_AGES)}

    for i in range(start, len(f_a_values)):
        f_a = f_a_values[i]
        a = A_FOUNDER * f_a
        aH = rho * a
        p0, p_partial, p_full, p_out, mean, sem = compute_data(a, aH, f_L)
        filepath = (f'Phase_Diagram_Delay/fL_{f_L:.2f}/'
                    f'rho_{rho:.2f}_fa_{f_a:.3f}/data.h5')
        save_run_hdf5(filepath, f_L, f_a, rho, mean, sem,
                      (p0, p_partial, p_full, p_out), t_grid, params)