import os
import numpy as np
import matplotlib.pyplot as plt
import h5py

from matplotlib import rc
import matplotlib.ticker as tkr
import matplotlib.colors as mcolors
import cmocean as cmo
from cmap import Colormap


# cmap=Colormap("colorbrewer:BuPu_9_r").to_mpl()
cmap = 'gnuplot'


from matplotlib.colors import LinearSegmentedColormap


def print_name(name, obj):
    """Function to print the name of groups and datasets in an HDF5 file."""
    if isinstance(obj, h5py.Group):
        print(f"Group: {name}")
    elif isinstance(obj, h5py.Dataset):
        print(f"Dataset: {name}, Shape: {obj.shape}, Dtype: {obj.dtype}")


def print_hdf5_contents(file_path):
    """Function to open an HDF5 file and print its contents."""
    with h5py.File(file_path, 'r') as f:
        f.visititems(print_name)


def data_to_plot(filename):
    # 1. Path to your data file
    filename = f'../Code/Phase_Diagram_eps_fa/{filename}.h5'

    eps_list = []
    fa_list = []
    p0_vals = []
    p3_vals = []
    p4_vals = []

    # 2. Extract values from HDF5 file
    with h5py.File(filename, 'r') as f:
        for eps_key in f.keys():
            eps_val = float(eps_key.replace('eps_', ''))

            for fa_key in f[eps_key].keys():
                fa_val = float(fa_key.replace('fa_', ''))

                grp = f[eps_key][fa_key]

                # Extract probabilities:
                probs = grp['probs'][()]
                p0_val = probs[0]  # E0
                p3_val = probs[3] + probs[2]
                p4_val = probs[1]  # E1

                eps_list.append(eps_val)
                fa_list.append(fa_val)
                p0_vals.append(p0_val)
                p3_vals.append(p3_val)
                p4_vals.append(p4_val)

    # Convert lists to NumPy arrays
    eps_arr = np.array(eps_list)
    fa_arr = np.array(fa_list)

    # 3. Create grid layout
    unique_fa = np.sort(np.unique(fa_arr))
    unique_eps = np.sort(np.unique(eps_arr))
    FA_grid, EPS_grid = np.meshgrid(unique_fa, unique_eps)

    n_eps = len(unique_eps)
    n_fa = len(unique_fa)

    P0_grid = np.array(p0_vals).reshape(n_eps, n_fa)
    P3_grid = np.array(p3_vals).reshape(n_eps, n_fa)
    P4_grid = np.array(p4_vals).reshape(n_eps, n_fa)

    return EPS_grid, FA_grid, P0_grid, P3_grid, P4_grid


# ------------------------------------------
# Begin figure
# Overall Details
rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
rc('text', usetex=True)

text_labels = [r'(\textbf{a})', r'(\textbf{b})', r'(\textbf{c})', r'(\textbf{d})', r'(\textbf{e})', r'(\textbf{f})',
               r'(\textbf{g})', r'(\textbf{h})', r'(\textbf{i})']
corners = {
    'top-left': dict(x=0.03, y=0.97, ha='left', va='top'),
    'top-right': dict(x=0.97, y=0.97, ha='right', va='top'),
    'bottom-left': dict(x=0.03, y=0.03, ha='left', va='bottom'),
    'bottom-right': dict(x=0.97, y=0.03, ha='right', va='bottom'),
}

# Define labels for each of the 5 rows on the right side
row_labels = [
    r'$\kappa = 0.00$',
    r'$\kappa = 0.25$',
    r'$\kappa = 0.50$',
    r'$\kappa = 0.75$',
    r'$\kappa = 1.00$'
]

pos = corners['top-left']  # choose the corner here

fig, axes = plt.subplots(5, 3, figsize=(10, 7), constrained_layout=True, dpi=900)
fig.set_constrained_layout_pads(hspace=0.1)

ax0 = axes[0, 0]
ax1 = axes[0, 1]
ax3 = axes[0, 2]
ax4 = axes[1, 0]
ax5 = axes[1, 1]
ax6 = axes[1, 2]
ax7 = axes[4, 0]
ax8 = axes[4, 1]
ax9 = axes[4, 2]



# ==========================================
# Row 0: 0.65_cabbagedata_0_2400_V2
# ==========================================
EPS_grid, FA_grid, P0_grid, P3_grid, P4_grid = data_to_plot(filename='0.75_primarydata_0_2400_V2')
datasets = [
    (P0_grid, 'P0 (Initial Pool / Density)', 'inferno'),
    (P3_grid, 'P3 (Probability / Density)', 'inferno'),
    (P4_grid, 'P4 (Probability / Density)', 'inferno'),
]
for ax, (grid_data, title, cmap_name) in zip(axes[0], datasets):
    contour = ax.contourf(FA_grid, EPS_grid, grid_data, levels=50, cmap=cmap)
    ax.set_xlim(FA_grid.min(), FA_grid.max())
    ax.set_ylim(EPS_grid.min(), EPS_grid.max())

# Hopf Bifurcation and Transcritical curves on ax1
fa = np.linspace(0.05, 2.4, 2000)
eps = np.linspace(0.1, 8, 2000)
r = 0.28
gamma_ref = 1.81e-3
K = 3500
kappa = 0.65
T_DEV = 16.0
betaW = 1.0 / T_DEV


def betah(eps):
    return 1 / (1.5 * eps)


def betap(eps):
    return 1 / (1 * eps)


gamma_critical = betap(1) / K


def fcrit(eps):
    return betap(eps) / (K * gamma_ref)


def compute_critical_hopf(eps):
    c2 = betaW / r
    c3 = betap(eps) / r

    term1 = (c2 + c3) ** 2 + c2 * c3
    discriminant = term1 ** 2 + 4 * c2 * c3 * (c2 + c3)
    c1_H = (term1 + np.sqrt(discriminant)) / (2 * c2)
    fa_H = (c1_H * r) / (gamma_ref * K)

    return c1_H, fa_H


falist = []
for e in eps:
    _, fa_val = compute_critical_hopf(e)
    falist.append(fa_val)

lo = np.array([fcrit(e) for e in eps])
hp = np.array(falist)

ax1.plot(hp, eps, '--', color='darkred', label='Hopf Bifurcation')
ax1.plot(lo, eps, '--', color='deepskyblue', label='Transcritical Bifurcation')

# ==========================================
# Row 1: 0.25_mixdata_0_2400_V2
# ==========================================
EPS_grid, FA_grid, P0_grid, P3_grid, P4_grid = data_to_plot(filename='0.25_hyperdata_0_2400_V2')
datasets = [
    (P0_grid, 'P0 (Initial Pool / Density)', 'inferno'),
    (P3_grid, 'P3 (Probability / Density)', 'inferno'),
    (P4_grid, 'P4 (Probability / Density)', 'inferno'),
]
for ax, (grid_data, title, cmap_name) in zip(axes[1], datasets):
    contour = ax.contourf(FA_grid, EPS_grid, grid_data, levels=50, cmap=cmap)
    ax.set_xlim(FA_grid.min(), FA_grid.max())
    ax.set_ylim(EPS_grid.min(), EPS_grid.max())

# ==========================================
# Row 2: 0.5_mixdata_0_2400_V2
# ==========================================
EPS_grid, FA_grid, P0_grid, P3_grid, P4_grid = data_to_plot(filename='0.5_hyperdata_0_2400_V2')
datasets = [
    (P0_grid, 'P0 (Initial Pool / Density)', 'inferno'),
    (P3_grid, 'P3 (Probability / Density)', 'inferno'),
    (P4_grid, 'P4 (Probability / Density)', 'inferno'),
]
for ax, (grid_data, title, cmap_name) in zip(axes[2], datasets):
    contour = ax.contourf(FA_grid, EPS_grid, grid_data, levels=50, cmap=cmap)
    ax.set_xlim(FA_grid.min(), FA_grid.max())
    ax.set_ylim(EPS_grid.min(), EPS_grid.max())

# ==========================================
# Row 3: 0.75_mixdata_0_2400_V2
# ==========================================
EPS_grid, FA_grid, P0_grid, P3_grid, P4_grid = data_to_plot(filename='0.75_hyperdata_0_2400_V2')
datasets = [
    (P0_grid, 'P0 (Initial Pool / Density)', 'inferno'),
    (P3_grid, 'P3 (Probability / Density)', 'inferno'),
    (P4_grid, 'P4 (Probability / Density)', 'inferno'),
]
for ax, (grid_data, title, cmap_name) in zip(axes[3], datasets):
    contour = ax.contourf(FA_grid, EPS_grid, grid_data, levels=50, cmap=cmap)
    ax.set_xlim(FA_grid.min(), FA_grid.max())
    ax.set_ylim(EPS_grid.min(), EPS_grid.max())

# ==========================================
# Row 4: 1.0_mixdata_0_2400_V2
# ==========================================
EPS_grid, FA_grid, P0_grid, P3_grid, P4_grid = data_to_plot(filename='1.0_hyperdata_0_2400_V2')
datasets = [
    (P0_grid, 'P0 (Initial Pool / Density)', 'inferno'),
    (P3_grid, 'P3 (Probability / Density)', 'inferno'),
    (P4_grid, 'P4 (Probability / Density)', 'inferno'),
]
for ax, (grid_data, title, cmap_name) in zip(axes[4], datasets):
    contour = ax.contourf(FA_grid, EPS_grid, grid_data, levels=50, cmap=cmap)
    ax.set_xlim(FA_grid.min(), FA_grid.max())
    ax.set_ylim(EPS_grid.min(), EPS_grid.max())

# ------------------------------------------
# Add Row Labels to the right of each row's final subplot
# ------------------------------------------
for i, label_text in enumerate(row_labels):
    axes[i, 2].text(
        1.05, 0.5, label_text,
        transform=axes[i, 2].transAxes,
        fontsize=13,
        rotation=270,
        ha='left',
        va='center'
    )

# ------------------------------------------
# Single Horizontal Colorbar Below the Figure
# ------------------------------------------
cbar = fig.colorbar(
    contour,
    ax=axes,
    orientation='horizontal',
    fraction=0.035,
    pad=0.08,
    ticks=[0.0, 0.25, 0.5, 0.75, 1.0],
    format=tkr.FormatStrFormatter('%.2f')
)
cbar.set_label('Outcome probability', fontsize=12, labelpad=8)

# Titles and adjustments
ax0.set_title('Aphid overexploitation', fontsize=15)
ax1.set_title('Coexistence', fontsize=15)
ax3.set_title('Aphid outbreak', fontsize=15)

# ax7.axhline(y=1, color='black', linestyle='--', lw=0.8)
# ax8.axhline(y=1, color='black', linestyle='--', lw=0.8)
# ax9.axhline(y=1, color='black', linestyle='--', lw=0.8)


ax7.set_xlabel('Attack rate multiplier, ' r'$f_a$', fontsize=14)
ax8.set_xlabel('Attack rate multiplier, ' r'$f_a$', fontsize=14)
ax9.set_xlabel('Attack rate multiplier, ' r'$f_a$', fontsize=14)
axes[2,0].set_ylabel('Longevity delay, ' r'$\varepsilon$', fontsize=20)

# Save figure
# plt.savefig('Fig_1.png', bbox_inches="tight")
plt.savefig('../Draft/V3/Fig_6.pdf', bbox_inches="tight")