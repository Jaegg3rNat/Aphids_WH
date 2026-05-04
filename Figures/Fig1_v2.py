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
def check_corrupt_files(mu_values,folder):
    """Check for corrupted or missing .h5 files by scanning existing folders."""

    base_folder = f"../Data/{folder}"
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
# check_corrupt_files(eps)
# ------------------------------------------
# ------------------------------------------
def collect_rho_dataset2(mu_values,folder):
    data = []
    base_folder = f"../Data/{folder}"


    for mu in mu_values:
        eps_path = f"{base_folder}/eps_{mu:.2f}"

        if not os.path.exists(eps_path):
            continue

        for gamma_folder in os.listdir(eps_path):
            if not gamma_folder.startswith("gammah_"):
                continue

                # Split the folder name
            parts = gamma_folder.split("_")
            gammah = float(parts[1])  # gammah_0.00 -> 0.00
            gamma = float(parts[3])  # gamma_0.00 -> 0.00

            file_path = os.path.join(eps_path, gamma_folder, "data.h5")


            try:
                with h5py.File(file_path, 'r') as f:
                    probs = f[f'eps_{mu:.2f}'][gamma_folder]['probs'][:]
                    # print(probs, np.sum(probs))

                    # store full probability vector
                    data.append((mu, gamma, probs[0], probs[1], probs[2],probs[3]))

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
    rho_matrix_3 = np.full((len(eps_vals), len(gamma_vals)), np.nan)

    eps_index = {v: i for i, v in enumerate(eps_vals)}
    gamma_index = {v: i for i, v in enumerate(gamma_vals)}

    for mu, gammah, val0, val1, val2,val3 in data:
        i = eps_index[mu]
        j = gamma_index[gammah]

        rho_matrix_0[i, j] = val0
        rho_matrix_1[i, j] = val1
        rho_matrix_2[i, j] = val2
        rho_matrix_3[i, j] = val3

    return eps_vals, gamma_vals, rho_matrix_0, rho_matrix_1, rho_matrix_2,rho_matrix_3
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

fig, ((ax1, ax2, ax3),(ax4,ax5,ax6),(ax7,ax8,ax9)) = plt.subplots(3, 3,figsize = (10,7), constrained_layout=True,dpi = 900)
fig.set_constrained_layout_pads(hspace=0.1)
# ------------------------------------------
# ------------------------------------------
data2 = collect_rho_dataset2(eps,'Phase_DiagramG_sweepH0')


eps_vals, gamma_vals, rho_matrix1, rho_matrix2, rho_matrix3 ,rho_matrix4= build_rho_matrices(data2)
# ------------------------------------------
# ------------------------------------------
cmap = 'gnuplot'
pm = ax1.imshow(rho_matrix1, aspect='auto', origin='lower',cmap =cmap, vmax =1, vmin =0,
               extent=[gamma_vals.min(), gamma_vals.max(), eps_vals.min(), eps_vals.max()])

ax2.imshow(rho_matrix2, aspect='auto', origin='lower',cmap =cmap, vmax =1, vmin =0,
               extent=[gamma_vals.min(), gamma_vals.max(), eps_vals.min(), eps_vals.max()])
ax3.imshow(rho_matrix4, aspect='auto', origin='lower',cmap =cmap, vmax =1, vmin =0,
               extent=[gamma_vals.min(), gamma_vals.max(), eps_vals.min(), eps_vals.max()])
# cbar = fig.colorbar(pm, ax=ax3, ticks=[0.0,0.25, 0.5,0.75, 1.0], format=tkr.FormatStrFormatter('%.2f'))
cbar = fig.colorbar(pm, ax=[ax1, ax2, ax3],
                    fraction=0.025, pad=0.02, ticks=[0.0,0.25, 0.5,0.75, 1.0], format=tkr.FormatStrFormatter('%.2f'))
cbar.set_label('Outcome Probability', rotation=270, fontsize=12, labelpad=22)

# # Details
# ax1.set_xlabel('Effective attack rate ratio, ' r'$\gamma/100\gamma_c$', fontsize=13)
# ax2.set_xlabel('Effective attack rate ratio, ' r'$\gamma/100\gamma_c $', fontsize=13)
# ax3.set_xlabel('Effective attack rate ratio, ' r'$\gamma/100\gamma_c $', fontsize=13)

ax1.set_title('Aphids Overexploitation', fontsize=15)
ax2.set_title('Coexistence', fontsize=15)
ax3.set_title('Aphids Outbreak', fontsize=15)

ax1.set_ylabel('Longevity Delay, ' r'$\epsilon$', fontsize=15, rotation=90)
# ------------------------------------------


# ------------------------------------------
data2 = collect_rho_dataset2(eps,'Phase_DiagramG_sweepH')
eps_vals, gamma_vals, rho_matrix1, rho_matrix2, rho_matrix3 ,rho_matrix4= build_rho_matrices(data2)
# ------------------------------------------
# ------------------------------------------
cmap = 'gnuplot'
pm = ax4.imshow(rho_matrix1, aspect='auto', origin='lower',cmap =cmap, vmax =1, vmin =0,
               extent=[gamma_vals.min(), gamma_vals.max(), eps_vals.min(), eps_vals.max()])

ax5.imshow(rho_matrix2 + rho_matrix3, aspect='auto', origin='lower',cmap =cmap, vmax =1, vmin =0,
               extent=[gamma_vals.min(), gamma_vals.max(), eps_vals.min(), eps_vals.max()])
ax6.imshow(rho_matrix4, aspect='auto', origin='lower',cmap =cmap, vmax =1, vmin =0,
               extent=[gamma_vals.min(), gamma_vals.max(), eps_vals.min(), eps_vals.max()])
# cbar = fig.colorbar(pm, ax=ax3, ticks=[0.0,0.25, 0.5,0.75, 1.0], format=tkr.FormatStrFormatter('%.2f'))
cbar = fig.colorbar(pm, ax=[ax4, ax5, ax6],
                    fraction=0.025, pad=0.02, ticks=[0.0,0.25, 0.5,0.75, 1.0], format=tkr.FormatStrFormatter('%.2f'))
cbar.set_label('Outcome Probability', rotation=270, fontsize=12, labelpad=22)

# # Details
ax4.set_xlabel('Effective attack rate ratio, ' r'$\gamma/100\gamma_c$', fontsize=13)
ax5.set_xlabel('Effective attack rate ratio, ' r'$\gamma/100\gamma_c $', fontsize=13)
ax6.set_xlabel('Effective attack rate ratio, ' r'$\gamma/100\gamma_c $', fontsize=13)



ax4.set_ylabel('Longevity Delay, ' r'$\epsilon$', fontsize=15, rotation=90)


# ------------------------------------------
colors = ['#1E88E5','#004D40', '#D81B60']
def data(eps, gamma):
    file_path = f'../Data/Phase_DiagramG_sweepH/eps_{eps:.2f}/gammah_{0:.2f}_gamma_{gamma:.2f}/data.h5'
    with h5py.File(file_path, 'r') as f:
        probs = f[f'eps_{eps:.2f}'][f'gammah_{0:.2f}_gamma_{gamma:.2f}']['probs'][:]
        print(probs)
        mean_data = f[f'eps_{eps:.2f}'][f'gammah_{0:.2f}_gamma_{gamma:.2f}']['mean'][:]
        sem_data = f[f'eps_{eps:.2f}'][f'gammah_{0:.2f}_gamma_{gamma:.2f}']['sem'][:]
        t_grid = f[f'eps_{eps:.2f}'][f'gammah_{0:.2f}_gamma_{gamma:.2f}']['t_grid'][:].flatten()
        f.close()
        return mean_data, sem_data, t_grid
ax7.axhline(y=1, color='black', linestyle='--', lw=0.8)
ax8.axhline(y=1, color='black', linestyle='--', lw=0.8)
ax9.axhline(y=1, color='black', linestyle='--', lw=0.8)

tau = 30
mean_data, sem_data, t_grid = data(150,1.4)

A_mean, M_mean, W_mean, H_mean = mean_data
A_sem, M_sem, W_sem, H_sem = sem_data
# --- Plot ---
ax7.plot(t_grid[::], A_mean[::], label='Aphids' ,color = colors[0])
line2, = ax7.plot(t_grid[::1], A_mean[::1],'o', label='Aphids' ,color = colors[0])

# ax4.fill_between(t_grid, A_mean - A_sem, A_mean + A_sem, alpha=0.3)
ax7.plot(t_grid[::], (W_mean[::]), label='Wasps',color = colors[1])
line3,= ax7.plot(t_grid[::15], (W_mean[::15]),'^', label='Wasps',color = colors[1])
# ax4.fill_between(t_grid, W_mean - W_sem, W_mean + W_sem, alpha=0.3)
ax7.plot(t_grid[::], (H_mean[::]), label='Hyperparasitoids',color = colors[2])
line4,= ax7.plot(t_grid[::15], (H_mean[::15]),'s', label='Hyperparasitoids',color = colors[2])

# ax4.fill_between(t_grid, H_mean - H_sem, H_mean + H_sem, alpha=0.3)
mean_data, sem_data, t_grid = data(75,0.9)

A_mean, M_mean, W_mean, H_mean = mean_data
A_sem, M_sem, W_sem, H_sem = sem_data
# --- Plot ---
ax8.plot(t_grid[::], A_mean[::], label='Aphids' ,color = colors[0])
ax8.plot(t_grid[::tau], A_mean[::tau],'o', label='Aphids' ,color = colors[0])

# ax4.fill_between(t_grid, A_mean - A_sem, A_mean + A_sem, alpha=0.3)
ax8.plot(t_grid[::], ([x/0.139 for x in W_mean[::]]), label='Wasps',color = colors[1])
ax8.plot(t_grid[::tau], ([x/0.139 for x in W_mean[::tau]]),'^', label='Wasps',color = colors[1])
# ax4.fill_between(t_grid, W_mean - W_sem, W_mean + W_sem, alpha=0.3)
ax8.plot(t_grid[::], (H_mean[::]), label='Hyperparasitoids',color = colors[2])
ax8.plot(t_grid[::tau], (H_mean[::tau]),'s', label='Hyperparasitoids',color = colors[2])
# ax4.fill_between(t_grid, H_mean - H_sem, H_mean + H_sem, alpha=0.3)
print(f'Final W value: {W_mean[-1]:.4f}, Final H value: {H_mean[-1]:.4f}')
mean_data, sem_data, t_grid = data(0,1.1)

A_mean, M_mean, W_mean, H_mean = mean_data
A_sem, M_sem, W_sem, H_sem = sem_data
# --- Plot ---
ax9.plot(t_grid[::], A_mean[::], label='Aphids' ,color = colors[0])
ax9.plot(t_grid[::tau], A_mean[::tau],'o', label='Aphids' ,color = colors[0])

# ax4.fill_between(t_grid, A_mean - A_sem, A_mean + A_sem, alpha=0.3)
ax9.plot(t_grid[::], ([x for x in W_mean[::]]), label='Wasps',color = colors[1])
ax9.plot(t_grid[::tau], ([x for x in W_mean[::tau]]),'^', label='Wasps',color = colors[1])
# ax4.fill_between(t_grid, W_mean - W_sem, W_mean + W_sem, alpha=0.3)
ax9.plot(t_grid[::], (H_mean[::]), label='Hyperparasitoids',color = colors[2])
ax9.plot(t_grid[::tau], (H_mean[::tau]),'s', label='Hyperparasitoids',color = colors[2])

ax7.set_xlabel("Simulation Time",fontsize = 15)
ax8.set_xlabel("Simulation Time",fontsize = 15)
ax9.set_xlabel("Simulation Time",fontsize = 15)
ax7.set_ylabel("Mean Population \n Abundance (log scale)", fontsize=13)


# plt.xlim(t_grid[0], xmax)
ax7.set_yscale('log')
ax8.set_yscale('log')
ax9.set_yscale('log')
ax7.set_ylim(5e-1,1e4)
ax7.set_xlim(-50,2000)
ax8.set_xlim(-50,2900)
ax9.set_xlim(-50,2900)
ax8.set_ylim(5e-1,1e4)
ax9.set_ylim(5e-1,1e4)
print(f'Final W value: {W_mean[-1]:.4f}, Final H value: {H_mean[-1]:.4f}')


text_labels = [r'(\textbf{a})', r'(\textbf{b})', r'(\textbf{c})', r'(\textbf{d})', r'(\textbf{e})', r'(\textbf{f})', r'(\textbf{g})', r'(\textbf{h})', r'(\textbf{i})']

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
ax4.text(0.024, 195, text_labels[3], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))
ax5.text(0.024, 195, text_labels[4], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))
ax6.text(0.024, 195, text_labels[5], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))
ax7.text(0.004, 1e4, text_labels[6], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))
ax8.text(0.004, 1e4, text_labels[7], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))
ax9.text(0.004, 1e4, text_labels[8], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))
#--------------------------------------------------
# Create a tuple of the axes
axes = (ax1, ax2, ax3,ax4,ax5,ax6,ax7,ax8,ax9)
for ax in axes:
    ax.tick_params(axis='both', which='major', labelsize=12)
ax7.set_yticks([1,10,100,1000])
ax8.set_yticks([1,10,100,1000])
ax9.set_yticks([1,10,100,1000])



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
plt.savefig('../Draft/V1/Fig_1.pdf', bbox_inches="tight")  #
