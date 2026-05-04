import os
import numpy as np
import matplotlib.pyplot as plt
import h5py

from matplotlib import rc
import matplotlib.ticker as tkr
import matplotlib.colors as mcolors
import os

from matplotlib.colors import LinearSegmentedColormap


# ------------------------------------------
# ------------------------------------------
def check_corrupt_files(mu_values):
    """Check for corrupted or missing .h5 files by scanning existing folders."""

    base_folder = "../Data/Phase_Diagram"
    corrupt_files = []

    for mu in mu_values:
        eps_path = f"{base_folder}/eps_{mu:.2f}"

        # Check if eps folder exists
        if not os.path.exists(eps_path):
            print(f"Missing eps folder: {eps_path}")
            corrupt_files.append(eps_path)
            continue

        # Loop over ALL gammah folders inside eps folder
        for gamma_folder in os.listdir(eps_path):

            if not gamma_folder.startswith("gammah_"):
                continue  # skip unrelated files/folders

            file_path = os.path.join(eps_path, gamma_folder, "data.h5")

            if not os.path.exists(file_path):
                print(f"Missing file: {file_path}")
                corrupt_files.append(file_path)
                continue

            # Try opening file
            try:
                with h5py.File(file_path, "r") as f:
                    _ = f.keys()
            except Exception as e:
                print(f"Corrupted file: {file_path} - Error: {e}")
                corrupt_files.append(file_path)

    print("\nList of corrupted or missing files:", corrupt_files)
    return corrupt_files


eps = np.arange(0,205,5)
print(eps)
check_corrupt_files(eps)
# ------------------------------------------
# ------------------------------------------
def collect_rho_dataset2(mu_values):
    data = []
    base_folder = "../Data/Phase_Diagram"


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
#
# Begin figure
 #
# Overall Details
rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
rc('text', usetex=True)
#
#
# # Configure Arial for text (no LaTeX)
# rc('font', **{
#     'family': 'sans-serif',
#     'sans-serif': ['Arial'],  # Use Arial for all text
#                  # Optional: set default font size
# })
# rc('text', usetex=True)      # Disable LaTeX for text (required for Arial)
#
# # Enable LaTeX *only for math* (to keep default symbols)
# rc('mathtext', fontset='cm')  # 'cm' = Computer Modern (default LaTeX math font)
#
# # # LaTeX preamble: Use Helvetica for text, but keep default math font
# # rc('text.latex', preamble=r'''
# #     \usepackage{arial}     % Helvetica for text
# #     \usepackage{amsmath}    % For proper math symbols
# #     \renewcommand{\familydefault}{\sfdefault}  % Force sans-serif (Helvetica)
# # ''')
# #
# ------------------------------------------
# ------------------------------------------

fig, ((ax1, ax2, ax3),(ax4,ax5,ax6)) = plt.subplots(2, 3,figsize = (10,5), constrained_layout=True,dpi = 900)
fig.set_constrained_layout_pads(hspace=0.1)
# ------------------------------------------
# ------------------------------------------
data2 = collect_rho_dataset2(eps)
eps_vals, gamma_vals, rho_matrix1, rho_matrix2, rho_matrix3 = build_rho_matrices(data2)
# ------------------------------------------
# ------------------------------------------
cmap = 'gnuplot'
pm = ax1.imshow(rho_matrix1, aspect='auto', origin='lower',cmap =cmap, vmax =1, vmin =0,
               extent=[gamma_vals.min(), gamma_vals.max(), eps_vals.min(), eps_vals.max()])

ax2.imshow(rho_matrix2, aspect='auto', origin='lower',cmap =cmap, vmax =1, vmin =0,
               extent=[gamma_vals.min(), gamma_vals.max(), eps_vals.min(), eps_vals.max()])
ax3.imshow(rho_matrix3, aspect='auto', origin='lower',cmap =cmap, vmax =1, vmin =0,
               extent=[gamma_vals.min(), gamma_vals.max(), eps_vals.min(), eps_vals.max()])
# cbar = fig.colorbar(pm, ax=ax3, ticks=[0.0,0.25, 0.5,0.75, 1.0], format=tkr.FormatStrFormatter('%.2f'))
cbar = fig.colorbar(pm, ax=[ax1, ax2, ax3],
                    fraction=0.025, pad=0.02, ticks=[0.0,0.25, 0.5,0.75, 1.0], format=tkr.FormatStrFormatter('%.2f'))
cbar.set_label('Outcome Probability', rotation=270, fontsize=11, labelpad=22)

# # Details
ax1.set_xlabel('Effective attack rate ratio, ' r'$\gamma_H/\gamma$', fontsize=13)
ax2.set_xlabel('Effective attack rate ratio, ' r'$\gamma_H/\gamma $', fontsize=13)
ax3.set_xlabel('Effective attack rate ratio, ' r'$\gamma_H/\gamma $', fontsize=13)

ax1.set_title('Aphids Overexploitation', fontsize=15)
ax2.set_title('Coexistence', fontsize=15)
ax3.set_title('Aphids Outbreak', fontsize=15)

ax1.set_ylabel('Longevity Delay, ' r'$\epsilon$', fontsize=15, rotation=90)
# ------------------------------------------
# ------------------------------------------
colors = ['#1E88E5','#004D40', '#D81B60']
def data(eps, gammah):
    file_path = f'../Data/Phase_Diagram/eps_{eps:.2f}/gammah_{gammah:.3f}/data.h5'
    with h5py.File(file_path, 'r') as f:
        probs = f[f'eps_{eps:.2f}'][f'gammah_{gammah:.3f}']['probs'][:]
        print(probs)
        mean_data = f[f'eps_{eps:.2f}'][f'gammah_{gammah:.3f}']['mean'][:]
        sem_data = f[f'eps_{eps:.2f}'][f'gammah_{gammah:.3f}']['sem'][:]
        t_grid = f[f'eps_{eps:.2f}'][f'gammah_{gammah:.3f}']['t_grid'][:].flatten()
        f.close()
        return mean_data, sem_data, t_grid
ax4.axhline(y=1, color='black', linestyle='--', lw=0.8)
ax5.axhline(y=1, color='black', linestyle='--', lw=0.8)
ax6.axhline(y=1, color='black', linestyle='--', lw=0.8)

tau = 30
mean_data, sem_data, t_grid = data(50,0)

A_mean, M_mean, W_mean, H_mean = mean_data
A_sem, M_sem, W_sem, H_sem = sem_data
# --- Plot ---
ax4.plot(t_grid[::], A_mean[::], label='Aphids' ,color = colors[0])
line2, = ax4.plot(t_grid[::1], A_mean[::1],'o', label='Aphids' ,color = colors[0])

# ax4.fill_between(t_grid, A_mean - A_sem, A_mean + A_sem, alpha=0.3)
ax4.plot(t_grid[::], (W_mean[::]), label='Wasps',color = colors[1])
line3,= ax4.plot(t_grid[::15], (W_mean[::15]),'^', label='Wasps',color = colors[1])
# ax4.fill_between(t_grid, W_mean - W_sem, W_mean + W_sem, alpha=0.3)
ax4.plot(t_grid[::], (H_mean[::]), label='Hyperparasitoids',color = colors[2])
line4,= ax4.plot(t_grid[::15], (H_mean[::15]),'s', label='Hyperparasitoids',color = colors[2])

# ax4.fill_between(t_grid, H_mean - H_sem, H_mean + H_sem, alpha=0.3)
mean_data, sem_data, t_grid = data(45,0.704)

A_mean, M_mean, W_mean, H_mean = mean_data
A_sem, M_sem, W_sem, H_sem = sem_data
# --- Plot ---
ax5.plot(t_grid[::], A_mean[::], label='Aphids' ,color = colors[0])
ax5.plot(t_grid[::tau], A_mean[::tau],'o', label='Aphids' ,color = colors[0])

# ax4.fill_between(t_grid, A_mean - A_sem, A_mean + A_sem, alpha=0.3)
ax5.plot(t_grid[::], ([x/0.109 for x in W_mean[::]]), label='Wasps',color = colors[1])
ax5.plot(t_grid[::tau], ([x/0.109 for x in W_mean[::tau]]),'^', label='Wasps',color = colors[1])
# ax4.fill_between(t_grid, W_mean - W_sem, W_mean + W_sem, alpha=0.3)
ax5.plot(t_grid[::], (H_mean[::]), label='Hyperparasitoids',color = colors[2])
ax5.plot(t_grid[::tau], (H_mean[::tau]),'s', label='Hyperparasitoids',color = colors[2])
# ax4.fill_between(t_grid, H_mean - H_sem, H_mean + H_sem, alpha=0.3)
print(f'Final W value: {W_mean[-1]:.4f}, Final H value: {H_mean[-1]:.4f}')
mean_data, sem_data, t_grid = data(10,2)

A_mean, M_mean, W_mean, H_mean = mean_data
A_sem, M_sem, W_sem, H_sem = sem_data
# --- Plot ---
ax6.plot(t_grid[::], A_mean[::], label='Aphids' ,color = colors[0])
ax6.plot(t_grid[::tau], A_mean[::tau],'o', label='Aphids' ,color = colors[0])

# ax4.fill_between(t_grid, A_mean - A_sem, A_mean + A_sem, alpha=0.3)
ax6.plot(t_grid[::], ([x for x in W_mean[::]]), label='Wasps',color = colors[1])
ax6.plot(t_grid[::tau], ([x for x in W_mean[::tau]]),'^', label='Wasps',color = colors[1])
# ax4.fill_between(t_grid, W_mean - W_sem, W_mean + W_sem, alpha=0.3)
ax6.plot(t_grid[::], (H_mean[::]), label='Hyperparasitoids',color = colors[2])
ax6.plot(t_grid[::tau], (H_mean[::tau]),'s', label='Hyperparasitoids',color = colors[2])

ax4.set_xlabel("Simulation Time")
ax5.set_xlabel("Simulation Time")
ax6.set_xlabel("Simulation Time")
ax4.set_ylabel("Mean Population \n Abundance (log scale)", fontsize=13)


# plt.xlim(t_grid[0], xmax)
ax4.set_yscale('log')
ax5.set_yscale('log')
ax6.set_yscale('log')
ax4.set_ylim(1e-1,1e4)
ax4.set_xlim(0,2000)
ax5.set_ylim(1e-1,1e4)
ax6.set_ylim(1e-1,1e4)
print(f'Final W value: {W_mean[-1]:.4f}, Final H value: {H_mean[-1]:.4f}')


text_labels = [r'(\textbf{a})', r'(\textbf{b})', r'(\textbf{c})', r'(\textbf{d})', r'(\textbf{e})', r'(\textbf{f})']

ax1.text(0.024, 195, text_labels[0], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))
ax2.text(0.024, 195, text_labels[1], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))
ax3.text(0.024, 195, text_labels[2], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))
ax4.text(0.004, 1e4, text_labels[3], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))
ax5.text(0.004, 1e4, text_labels[4], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))
ax6.text(0.004, 1e4, text_labels[5], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))
# --------------------------------------------------


target = np.array([0.7, 0.3])
tolerance = 0.12

def find_matching_region(data):
    region = []

    for mu, gammah, p0, p1, p2 in data:
        p = np.array([p0, p1, p2])
        dist = np.linalg.norm(abs(p - target))

        if dist <= tolerance:
            region.append((mu, gammah))

    return region
def find_matching_region2(data):
    region = []

    for mu, gammah, p0, p1, p2 in data:
        p = np.array([p0, p2])
        dist = np.linalg.norm(abs(p - target))

        if dist <= tolerance:
            region.append((mu, gammah))

    return region
region = find_matching_region2(data2)
mu_val = [r[0] for r in region]
gamma_val = [r[1] for r in region]
# ax2.scatter( gamma_val,mu_val, color='red', label='Matching region',alpha =0.2)

target = np.array([0.5, 0.2, 0.3])
tolerance = 0.12
region = find_matching_region(data2)
mu_val = [r[0] for r in region]
gamma_val = [r[1] for r in region]
# ax2.scatter( gamma_val,mu_val, color='blue', label='Matching region',alpha =0.3)



# After creating your plots...
fig.legend(handles =[line2, line3 ,line4],
          loc='upper center',
          bbox_to_anchor=(0.5, 0.),
          frameon=True,
          fancybox=True,
          shadow=False,
          ncol=3,
           fontsize = 12)
# ==================================================
# ==================================================
# plt.savefig('Fig_1.png', bbox_inches="tight")  #
plt.savefig('Fig_1.pdf', bbox_inches="tight")  #
