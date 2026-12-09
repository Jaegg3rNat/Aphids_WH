import os
import numpy as np
import matplotlib.pyplot as plt
import h5py
from matplotlib import rc
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib import cm
from matplotlib.patches import Patch


# ------------------------------------------
# Data reading function for new format
# ------------------------------------------
def data_to_plot(filename):
    """Read new-format HDF5 data: /eps_X/fa_Y/probs"""
    filename = f'../Code/Phase_Diagram_eps_fa/{filename}.h5'

    eps_list = []
    fa_list = []
    p0_vals = []
    p1_vals = []
    p3_vals = []
    p4_vals = []

    with h5py.File(filename, 'r') as f:
        for eps_key in f.keys():
            eps_val = float(eps_key.replace('eps_', ''))

            for fa_key in f[eps_key].keys():
                fa_val = float(fa_key.replace('fa_', ''))

                grp = f[eps_key][fa_key]
                probs = grp['probs'][()]

                p0_val = probs[0]
                p1_val = probs[2]       # E0
                p3_val = probs[3]       # E3 (combined, matching old E2/E3 grouping)
                p4_val = probs[1]       # E1

                eps_list.append(eps_val)
                fa_list.append(fa_val)
                p0_vals.append(p0_val)
                p1_vals.append(p1_val)
                p3_vals.append(p3_val)
                p4_vals.append(p4_val)

    eps_arr = np.array(eps_list)
    fa_arr = np.array(fa_list)

    unique_fa = np.sort(np.unique(fa_arr))
    unique_eps = np.sort(np.unique(eps_arr))
    FA_grid, EPS_grid = np.meshgrid(unique_fa, unique_eps)

    n_eps = len(unique_eps)
    n_fa = len(unique_fa)

    P0_grid = np.array(p0_vals).reshape(n_eps, n_fa)
    P1_grid = np.array(p1_vals).reshape(n_eps, n_fa)
    P3_grid = np.array(p3_vals).reshape(n_eps, n_fa)
    P4_grid = np.array(p4_vals).reshape(n_eps, n_fa)

    return EPS_grid, FA_grid, P0_grid, P1_grid, P3_grid, P4_grid, unique_eps, unique_fa


# ------------------------------------------
# Figure setup
# ------------------------------------------
rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
rc('text', usetex=True)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.2), constrained_layout=True, dpi=900)

colors = ['#E3D5B8', '#3E5C9A', '#8EA786', '#C96B5C']
cmap = ListedColormap(colors)

# ---------------------------------------------------------
# First Plot: cabbagedata_0_2400
# ---------------------------------------------------------
EPS_grid, FA_grid, P0_grid, P1_grid, P3_grid, P4_grid, unique_eps, unique_fa = data_to_plot('0.75_primarydata_0_2400_V2')
print(unique_fa)

probs = np.stack([P0_grid, P1_grid, P3_grid, P4_grid], axis=0)
phase = np.argmax(probs, axis=0)

# Cell boundaries
eps_edges = np.zeros(len(unique_eps) + 1)
fa_edges = np.zeros(len(unique_fa) + 1)

eps_edges[1:-1] = (unique_eps[:-1] + unique_eps[1:]) / 2
fa_edges[1:-1] = (unique_fa[:-1] + unique_fa[1:]) / 2

eps_edges[0] = unique_eps[0] - 0.5 * (unique_eps[1] - unique_eps[0])
eps_edges[-1] = unique_eps[-1] + 0.5 * (unique_eps[-1] - unique_eps[-2])
fa_edges[0] = unique_fa[0] - 0.5 * (unique_fa[1] - unique_fa[0])
fa_edges[-1] = unique_fa[-1] + 0.5 * (unique_fa[-1] - unique_fa[-2])

ax1.pcolormesh(fa_edges, eps_edges, phase, cmap=cmap, shading='flat', vmin=0, vmax=3)
ax1.set_xlim(fa_edges[0], fa_edges[-1])
ax1.set_ylim(eps_edges[0], eps_edges[-1])


# ---------------------------------------------------------
# Second Plot: mixdata_0_2400
# ---------------------------------------------------------
EPS_grid, FA_grid, P0_grid, P1_grid, P3_grid, P4_grid, unique_eps, unique_fa = data_to_plot('0.75_hyperdata_0_2400_V2')
print(unique_fa)

probs = np.stack([P0_grid, P1_grid, P3_grid, P4_grid], axis=0)
phase = np.argmax(probs, axis=0)

# Target matching
target1 = [0.71,0,0.29]        # Target for first scatter (p0, p4)
target2 = [0.5, 0.2, 0.3]   # Target for second scatter (p0, p3, p4)
tolerance = 0.1
target = np.asarray(target1, dtype=float)
target2 = np.asarray(target2, dtype=float)

distance = np.sqrt((P0_grid - target1[0])**2 + (P3_grid - target1[1])**2 + (P4_grid - target1[2])**2)
distance2 = np.sqrt((P0_grid - target2[0])**2 + (P3_grid - target2[1])**2 + (P4_grid - target2[2])**2)

matching = distance <= tolerance
matching2 = distance2 <= tolerance

# Cell boundaries for ax2
eps_edges = np.zeros(len(unique_eps) + 1)
fa_edges = np.zeros(len(unique_fa) + 1)

eps_edges[1:-1] = (unique_eps[:-1] + unique_eps[1:]) / 2
fa_edges[1:-1] = (unique_fa[:-1] + unique_fa[1:]) / 2

eps_edges[0] = unique_eps[0] - 0.5 * (unique_eps[1] - unique_eps[0])
eps_edges[-1] = unique_eps[-1] + 0.5 * (unique_eps[-1] - unique_eps[-2])
fa_edges[0] = unique_fa[0] - 0.5 * (unique_fa[1] - unique_fa[0])
fa_edges[-1] = unique_fa[-1] + 0.5 * (unique_fa[-1] - unique_fa[-2])

ax2.pcolormesh(fa_edges, eps_edges, phase, cmap=cmap, shading='flat', vmin=0, vmax=3)

# Scatter markers with explicit labels for ax2 legend
ax2.scatter(
    FA_grid[matching],
    EPS_grid[matching],
    marker ='*',  color='red', label='CabbageHyper',alpha =0.6,
    zorder=10
)

ax2.scatter(
    FA_grid[matching2],
    EPS_grid[matching2],
    marker = '^', color='deepskyblue', label='MixHyper',alpha =0.6,
    zorder=10
)

# Inside ax2 legend for square and triangle markers
ax2.legend(loc='upper right', frameon=True, fontsize=8)


# ---------------------------------------------------------
# Overall Legend (Figure-level for P0, P1, P3, P4)
# ---------------------------------------------------------
legend_elements = [
    Patch(facecolor=colors[0], label=r'$\pi_0$ largest'),
    Patch(facecolor=colors[3], label=r'$\pi_1$ largest'),
    Patch(facecolor=colors[1], label=r'$\pi_2$ largest'),
    Patch(facecolor=colors[2], label=r'$\pi_3$ largest')
]

fig.legend(
    handles=legend_elements,
    loc='upper center',
    bbox_to_anchor=(0.5, 1.09),
    frameon=True,
    fancybox=True,
    shadow=False,
    ncol=4,
    fontsize=10
)





ax1.text(1.1, 5, 'Overexploitation', fontsize=11,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="gainsboro", ec="none", lw=0.6, alpha=1))
ax1.text(0.15, 2.5, 'Coexistence', fontsize=11,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="gainsboro", ec="none", lw=0.6, alpha=1))
ax2.text(1.1, 6.5, 'Overexploitation', fontsize=11,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="gainsboro", ec="none", lw=0.6, alpha=1))
ax2.text(1.6, 2.5, r'{Outbreak}', fontsize=11,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="gainsboro", ec="none", lw=0.6, alpha=1))
ax2.text(0.2, 4, '  Full \n Coexistence', fontsize=11,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="gainsboro", ec="none", lw=0.6, alpha=1))


ax1.set_ylabel(r'Longevity delay, $\varepsilon$',fontsize=14)
ax1.set_xlabel(r'Attack rate multiplier, ' r'$f_a$',fontsize=14)
ax2.set_xlabel(r'Attack rate multiplier, ' r'$f_a$',fontsize=14)



plt.savefig('../Draft/Aphids/Fig_5.pdf', bbox_inches="tight")
