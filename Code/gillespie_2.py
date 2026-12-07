'''
 CODE VERSION _v2.02.00
'''
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import sys
from scipy.interpolate import interp1d
import h5py
import os


def RUN_POPULATION(A, M, W, H ,t , tmax ,gamma,gammah):
    history = []
    while t < tmax:

        rates = [
            r * A,  # birth
            r * A * (A - 1) / K,  # competition
            gamma * A * W,  # infection
            beta * M,  # M -> W
            gammah * H * M,  # H consumes M
            # gamma2 * M,
            delta * W,  # W decay
            sigma * H  # H death
        ]

        a0 = sum(rates)
        if a0 == 0:
            break

        r1 = 1.0 - np.random.rand()
        dt = -np.log(r1) / a0
        t += dt

        r2 = np.random.rand()
        event = r2 * a0
        cumulative = 0

        for i, rate in enumerate(rates):
            cumulative += rate
            if event < cumulative:
                if i == 0:
                    A += 1
                elif i == 1:
                    A -= 1
                elif i == 2:
                    A -= 1
                    M += 1
                elif i == 3:
                    M -= 1
                    W += 1
                elif i == 4:
                    M -= 1
                    H += 1
                elif i == 5:
                    W -= 1
                elif i == 6:
                    H -= 1

                break

        history.append((t, A, M, W, H))

    return history

def interpolate_run(history, t_grid):
    history = np.array(history)
    t = history[:, 0]
    A = history[:, 1]
    M = history[:, 2]
    W = history[:, 3]
    H = history[:, 4]

    # Create interpolation functions
    fA = interp1d(t, A, bounds_error=False, fill_value=(A[0], A[-1]))
    fM = interp1d(t, M, bounds_error=False, fill_value=(M[0], M[-1]))
    fW = interp1d(t, W, bounds_error=False, fill_value=(W[0], W[-1]))
    fH = interp1d(t, H, bounds_error=False, fill_value=(H[0], H[-1]))

    return np.vstack([
        fA(t_grid),
        fM(t_grid),
        fW(t_grid),
        fH(t_grid)
    ])

def compute_data(gamma,gammah):
    # Run multiple simulations



    all_runs = []
    extinct_A = 0
    coexist_full = 0
    coexist_partial = 0
    outbreak = 0

    n_runs = 2000
    for _ in tqdm(range(n_runs)):
        history = RUN_POPULATION(A0, M0, W0, H0, 0, tmax,gamma,gammah)

        # Skip empty runs early
        if len(history) == 0:
            continue

        # --- Interpolation ---
        interp_data = interpolate_run(history, t_grid)

        all_runs.append(interp_data)

        # --- Final state classification ---
        A, M, W, H = history[-1][1:]

        if A == 0:
            # Overexploitation: Aphids are gone.
            extinct_A += 1

        elif (W > 0 or M > 0):
            # Coexistence: Primary parasitoids are still present (as adults or mummies).
            # You can further sub-divide this if you want to track if H survived.
            if H > 0:
                coexist_full += 1  # All three levels
            else:
                coexist_partial += 1  # Only Aphids and Primaries

        elif A > 0 and W == 0 and M == 0:
            # Outbreak: Aphids survive, but all primary parasitoid stages are extinct.
            # (Note: If W and M are 0, H will eventually die anyway as it has no hosts)
            outbreak += 1

    # --- Convert to array safely ---
    all_runs_array = np.stack(all_runs)
    # shape → (N_effective, time, 4)

    # print("Shape of all_runs_array:", all_runs_array.shape)

    # --- Statistics ---
    mean_traj = np.mean(all_runs_array, axis=0)
    std_traj = np.std(all_runs_array, axis=0)
    sem_traj = std_traj / np.sqrt(all_runs_array.shape[0])

    # If mean_traj has 5 columns, skip the first one (time)
    if mean_traj.ndim == 2 and mean_traj.shape[1] == 5:
        mean_data = mean_traj[:, 1:]  # Remove time column
        sem_data = sem_traj[:, 1:]  # Remove time column
    else:
        mean_data = mean_traj
        sem_data = sem_traj

    # # Unpack the data (transpose first to get variables as rows)
    # A_mean, M_mean, W_mean, H_mean = mean_data
    # A_sem, M_sem, W_sem, H_sem = sem_data
    # # --- Plot ---
    # plt.figure(figsize=(8, 6))
    #
    # plt.plot(t_grid, A_mean, label='A')
    # plt.fill_between(t_grid, A_mean - A_sem, A_mean + A_sem, alpha=0.3)
    #
    # # plt.plot(t_grid, M_mean, label='M')
    # # plt.fill_between(t_grid, M_mean - M_sem, M_mean + M_sem, alpha=0.3)
    #
    # plt.plot(t_grid, W_mean, label='W')
    # plt.fill_between(t_grid, W_mean - W_sem, W_mean + W_sem, alpha=0.3)
    #
    # plt.plot(t_grid, H_mean, label='H')
    # plt.fill_between(t_grid, H_mean - H_sem, H_mean + H_sem, alpha=0.3)
    #
    # plt.xlabel("Time")
    # plt.ylabel("Population")
    # plt.legend()
    # plt.tight_layout()
    # plt.show()
    #
    # # --- Probabilities ---
    # N_eff = all_runs_array.shape[0]
    #
    # print("Extinction (A=0):", extinct_A / n_runs)
    # print("Coexistence:", coexist / n_runs)
    # print("A survives, W extinct:", A_only / n_runs)

    return extinct_A / n_runs, coexist_partial / n_runs,coexist_full / n_runs, outbreak / n_runs , mean_data, sem_data
'''' 
========================================================================================================================
'''
def save_run_hdf5(filename, eps,gamma, gammah, mean_data, sem_data, probs, t_grid,params):
    # 1. Ensure the directory FOR THE FILE exists
    file_dir = os.path.dirname(filename)
    if file_dir and not os.path.exists(file_dir):
        os.makedirs(file_dir)
    # 2. Define the INTERNAL HDF5 path
    group_path = f"eps_{eps:.2f}/gammah_{gammah:.2f}_gamma_{gamma:.2f}"
    with h5py.File(filename, 'a') as f:
        # require_group automatically creates parent groups inside the HDF5 file
        grp = f.require_group(group_path)
        # 3. Overwrite datasets if they exist
        datasets = {
            "mean": mean_data,
            "sem": sem_data,
            "probs": np.array(probs),
            "t_grid": t_grid
        }
        for key, data in datasets.items():
            if key in grp:
                del grp[key]
            grp.create_dataset(key, data=data)

        for key, data in params.items():
            if key in grp:
                del grp[key]
            grp.create_dataset(key, data=data)
        f.close()

    print(f"Successfully saved to {filename} at {group_path}")
'''' 
=============================================================
=============================================================
=============================================================
'''
#Global Biological Parameters
r = 0.345            # Aphid reproduction rate (1 per week)
K = 3500                # Carrying capacity of the Aphids
beta = 1/(6) #death rate of mummies

eps = 0#float(sys.argv[1])                 # Sugar Longevity delay
m0 = 1/(2)        #wasps base mortality
GAMMA_CRITICAL =  m0/K   #Critical attack rate for coexistence in the deterministic model

print(GAMMA_CRITICAL)
print(GAMMA_CRITICAL*100)

delta = 1/(1+ eps)
sigma = 1/(2+ eps)

values = np.linspace(0, 1.4, 140)
gamma_list = ( values* GAMMA_CRITICAL*100).tolist()
print(gamma_list)


t = 0
tmax = int(16*7)
t_grid = np.linspace(0, tmax, 500)

A0, M0, W0, H0 = 2500, 70, 30, 6
'''' 
=============================================================
=============================================================
=============================================================
'''
params = {"A0": A0,
              "M0": M0,
              "W0": W0,
              "H0": H0,
              }

# for i, gamma in enumerate(gamma_list[int(sys.argv[2]):]):
for i, gamma in enumerate(gamma_list[2:]):
    gammah =  gamma #0 *GAMMA_CRITICAL
    p1,p2,p3,p4, mean ,stde = compute_data(gamma,gammah)
    # print(p1, p2, p3)
    # plt.plot(t_grid, mean[0], label='A')
    # plt.show()


    # filepath = f'Phase_DiagramG_sweepH/eps_{eps:.2f}/gammah_{gammah:.2f}_gamma_{values[i+int(sys.argv[2])]:.2f}/data.h5'
    # save_run_hdf5(filepath,eps, values[i+int(sys.argv[2])],gammah, mean, stde, (p1,p2,p3,p4), t_grid,params)