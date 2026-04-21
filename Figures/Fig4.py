import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import ternary
from matplotlib import rc
import os , h5py
import matplotlib.ticker as tkr

rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
rc('text', usetex=True)

points0 = np.loadtxt('../Data/points.csv', delimiter=',', skiprows=1)
points1 = np.loadtxt('../Data/points2.csv', delimiter=',', skiprows=1)
points2 = np.loadtxt('../Data/points3.csv', delimiter=',', skiprows=1)
datasets = [points0, points1, points2]
# Create 3 subplots
fig, axes = plt.subplots(2, 3, figsize=(12, 7), dpi=900,gridspec_kw={'height_ratios': [2,1],'wspace': 0.2,
        'hspace': 0.2} )

ternary_plots = []   # store ternary objects for top row
bottom_axes = []     # store bottom axes for regular plots

pmix = [(0.5,0.2,0.3)]
pcab = [(0.7,0.,0.3)]




eps = np.arange(0,205,5)
# ------------------------------------------
# ------------------------------------------
def collect_rho_dataset2(mu_values,value):
    data = []
    base_folder = f"../Data/{value}"

    for mu in mu_values:
        eps_path = f"{base_folder}/eps_{mu:.2f}"

        if not os.path.exists(eps_path):
            continue

        for gamma_folder in os.listdir(eps_path):
            if not gamma_folder.startswith("gammah_"):
                continue

            gammah = float(gamma_folder.split("_")[1])
            file_path = os.path.join(eps_path, gamma_folder, "data.h5")

            try:
                with h5py.File(file_path, 'r') as f:
                    probs = f[f'eps_{mu:.2f}'][gamma_folder]['probs'][:]

                    # store full probability vector
                    data.append((mu, gammah, probs[0], probs[1], probs[2]))

            except:
                continue

    return data
# ------------------------------------------
# ------------------------------------------
def build_rho_matrices(data):
    data = np.array(data)

    eps_vals = np.unique(data[:, 0])
    gamma_vals = np.unique(data[:, 1])

    # Initialize 3 matrices (one per probs[i])
    rho_matrix_0 = np.full((len(eps_vals), len(gamma_vals)), np.nan)
    rho_matrix_1 = np.full((len(eps_vals), len(gamma_vals)), np.nan)
    rho_matrix_2 = np.full((len(eps_vals), len(gamma_vals)), np.nan)

    eps_index = {v: i for i, v in enumerate(eps_vals)}
    gamma_index = {v: i for i, v in enumerate(gamma_vals)}

    for mu, gammah, val0, val1, val2 in data:
        i = eps_index[mu]
        j = gamma_index[gammah]

        rho_matrix_0[i, j] = val0
        rho_matrix_1[i, j] = val1
        rho_matrix_2[i, j] = val2

    return eps_vals, gamma_vals, rho_matrix_0, rho_matrix_1, rho_matrix_2
# ------------------------------------------
# -----------------------------------------


folder = ['Phase_Diagram','Phase_Diagram90','Phase_Diagram80']

for col in range(3):
    # Top axis (row 0) -> ternary plot
    ax_top = axes[0, col]
    tax = ternary.TernaryAxesSubplot(ax=ax_top, scale=1)

    # Add colored triangle background
    tri_vertices = [(0, 0), (1, 0), (0.5, np.sqrt(3) / 2)]
    bg = mpatches.Polygon(tri_vertices, facecolor='dimgray', edgecolor='none', zorder=0,alpha =0.7)
    ax_top.add_patch(bg)


    ternary_plots.append(tax)
    ax_top.axis('off')

    # Bottom axis (row 1) -> normal Matplotlib plot
    ax_bottom = axes[1, col]
    ax_bottom.set_aspect(1)  # makes the data scale 1:1
    ax_bottom.set_xlabel(r'$\gamma_h/\gamma$', fontsize=12)
    bottom_axes.append(ax_bottom)
    data2 = collect_rho_dataset2(eps,folder[col])
    eps_vals, gamma_vals, rho_matrix1, rho_matrix2, rho_matrix3 = build_rho_matrices(data2)
    cmap = 'gnuplot'
    pm = ax_bottom.imshow(rho_matrix2, aspect='auto', origin='lower', cmap=cmap, vmax=1, vmin=0,
               extent=[gamma_vals.min(), gamma_vals.max(), eps_vals.min(), eps_vals.max()])


cbar = fig.colorbar(pm, ax=bottom_axes[-1],
                        fraction=0.045, pad=0.02, ticks=[0.0, 0.25, 0.5, 0.75, 1.0],
                        format=tkr.FormatStrFormatter('%.2f'))
cbar.set_label('Coexistence Probability', rotation=270, fontsize=10, labelpad=22)

bottom_axes[0].set_ylabel(r'Longevity Delay, $\epsilon$', fontsize=12)
i = 0
for tax in ternary_plots:
    tax.scatter(datasets[i], marker='.', color='snow', s=8, alpha=1)

    tax.left_axis_label(r"$p_{out}$", fontsize=14, offset=0.18)
    tax.right_axis_label(r"$p_{coex}$", fontsize=14, offset=0.18)
    tax.bottom_axis_label(r"$p_{over}$", fontsize=14, offset=0.04)
    tax.ticks(axis='lbr', multiple=0.2, linewidth=1, tick_formats="%.1f", fontsize=9, offset=0.02)
    tax.gridlines(color='black', multiple=0.05, linewidth=0.5)
    tax.clear_matplotlib_ticks()
    tax.scatter(pmix, marker='o', color='red', s=18, alpha=1)
    tax.scatter(pcab, marker='o', color='blue', s=18, alpha=1)
    i+= 1

text_labels = [r'(\textbf{a})', r'(\textbf{b})', r'(\textbf{c})', r'(\textbf{d})', r'(\textbf{e})', r'(\textbf{f})']

bottom_axes[0].text(0, 200*3.3, text_labels[0], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))
bottom_axes[1].text(0, 200*3.3, text_labels[1], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))
bottom_axes[2].text(0, 200*3.3, text_labels[2], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))

bottom_axes[0].text(0.05, 190, text_labels[3], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))
bottom_axes[1].text(0.05, 190, text_labels[4], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))
bottom_axes[2].text(0.05, 190, text_labels[5], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))



plt.savefig('../Draft/V1/Fig_4.pdf', bbox_inches="tight")