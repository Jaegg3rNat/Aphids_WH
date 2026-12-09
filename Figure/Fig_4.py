import os
import numpy as np
import matplotlib.pyplot as plt
import h5py

from matplotlib import rc
import matplotlib.ticker as tkr
import matplotlib.colors as mcolors
import os
import cmocean as cmo

from matplotlib.colors import LinearSegmentedColormap
#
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
    filename1 = f'../Code/Phase_Diagram_eps_fa/{filename}.h5'

    eps_list = []
    fa_list = []
    p0_vals = []
    p3_vals = []
    p4_vals = []

    # 2. Extract values from HDF5 file
    with h5py.File(filename1, 'r') as f:

      for eps_key in f.keys():
        eps_val = float(eps_key.replace('eps_', ''))

        for fa_key in f[eps_key].keys():
          fa_val = float(fa_key.replace('fa_', ''))

          grp = f[eps_key][fa_key]



          # Extract probabilities:
          probs = grp['probs'][()]
          p0_val = probs[0] #E0
          p3_val = probs[3] + probs[2]
          p4_val = probs[1] #E1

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
    f.close()
    return EPS_grid, FA_grid, P0_grid, P3_grid, P4_grid
# ------------------------------------------
# -----------------------------------------
#
# Begin figure
 #
# Overall Details
rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
rc('text', usetex=True)
# #

# # ------------------------------------------
# # ------------------------------------------

text_labels = [r'(\textbf{A})', r'(\textbf{B})', r'(\textbf{C})', r'(\textbf{D})', r'(\textbf{E})', r'(\textbf{F})', r'(\textbf{G})', r'(\textbf{H})', r'(\textbf{I})']
corners = {
    'top-left':     dict(x=0.03, y=0.97, ha='left',  va='top'),
    'top-right':    dict(x=0.97, y=0.97, ha='right', va='top'),
    'bottom-left':  dict(x=0.03, y=0.03, ha='left',  va='bottom'),
    'bottom-right': dict(x=0.97, y=0.03, ha='right', va='bottom'),
}

pos = corners['top-left']   # choose the corner here


fig, axes = plt.subplots(3, 3,figsize = (10,7), constrained_layout=True,dpi = 900)
fig.set_constrained_layout_pads(hspace=0.1)
ax0 = axes[0, 0]
ax1 = axes[0, 1]
# ax2 = axes[0, 2]
ax3 = axes[0, 2]
ax4 = axes[1, 0]
ax5 = axes[1, 1]
ax6 = axes[1, 2]

ax7 = axes[2, 0]
ax9 = axes[2, 2]
ax8 = axes[2, 1]



EPS_grid, FA_grid, P0_grid, P3_grid, P4_grid = data_to_plot(filename='0.75_primarydata_0_2400_V2')



# ------------------------------------------
# ------------------------------------------
cmap = 'gnuplot'

datasets = [
    (P0_grid, 'P0 (Initial Pool / Density)', 'inferno'),
    (P3_grid, 'P3 (Probability / Density)', 'inferno'),
    (P4_grid, 'P4 (Probability / Density)', 'inferno'),
]
count = 0
for ax, (grid_data, title, cmap_name) in zip(axes[0], datasets):

  contour = ax.contourf(
      FA_grid, EPS_grid, grid_data, levels=50, cmap=cmap, vmin =0, vmax = 1
  )
  ax.set_xlim(FA_grid.min(), FA_grid.max())
  ax.set_ylim(EPS_grid.min(), EPS_grid.max())
  ax.text(pos['x'], pos['y'], text_labels[count], fontsize=14,
          transform=ax.transAxes,
          ha=pos['ha'], va=pos['va'],
          bbox=dict(boxstyle="round,pad=0.23",
                    fc="white", ec="black", lw=0.6, alpha=1))
  count+=1
  if ax == axes[0,0]:
      cbar = fig.colorbar(contour, ax=axes[0],
                          fraction=0.025, pad=0.02, ticks=[0.0, 0.25, 0.5, 0.75, 1.0],
                          format=tkr.FormatStrFormatter('%.2f'))
      cbar.set_label('Outcome probability', rotation=270, fontsize=12, labelpad=22)

print(np.max(P0_grid), np.max(P3_grid), np.max(P4_grid))
fa = np.linspace(0.05, 2.4, 2000)
eps = np.linspace(0.1,8,2000)
# #-----------------------
r = 0.28
gamma_ref = 1.81e-3
K = 3500
kappa = 0.65
#
T_DEV = 16.0               # mummy development time, parasitisation -> emergence (d)
                # centre of the hyperparasitoid window (d)
betaW = 1.0 / T_DEV        # M -> P (d^-1)

#
Nscale = K
def betah(eps):
    return 1/(1.5*eps)
def betap(eps):
    return 1/(1*eps)
gamma_critical = betap(1) /K

#
def fcrit(eps):
    return betap(eps)/(K*gamma_ref)
#
#

def compute_critical_hopf( eps):
    """
    Computes the critical dimensionless parameter c_1^H and the
    corresponding critical attack rate multiplier f_a^H at the Hopf bifurcation.

    Parameters:
    - r: intrinsic growth rate of aphids
    - beta_W: mortality/transition rate of healthy mummies
    - beta_P: mortality rate of primary parasitoids
    - K: carrying capacity of aphids
    - gamma_ref: reference attack rate

    Returns:
    - c1_H: critical dimensionless c_1 value
    - fa_H: critical f_a value for the Hopf bifurcation
    """
    # Step 1: Compute rescaled parameters c_2 and c_3
    c2 = betaW / r
    c3 = betap(eps) / r

    # Step 2: Compute terms for the quadratic equation c_2*c1^2 - [c2*c3 + (c2+c3)^2]*c1 - c3(c2+c3) = 0
    term1 = (c2 + c3)**2 + c2 * c3
    discriminant = term1**2 + 4 * c2 * c3 * (c2 + c3)

    # Step 3: Solve for the positive root c_1^H
    c1_H = (term1 + np.sqrt(discriminant)) / (2 * c2)

    # Step 4: Transform back to biological parameter f_a^H
    # Since c_1 = (f_a * gamma_ref * K) / r => f_a = (c_1 * r) / (gamma_ref * K)
    fa_H = (c1_H * r) / (gamma_ref * K)

    return c1_H, fa_H
falist = []
for e in eps:
    _, fa = compute_critical_hopf(e)
    falist.append(fa)



lo = np.array([fcrit(e) for e in eps])
hp = np.array(falist)

ax1.plot(hp, eps, '--',color= 'darkred', label='Hopf Bifurcation')
ax1.plot( lo,eps, '--',color= 'deepskyblue', label='Transcritical Bifurcation')

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%








EPS_grid, FA_grid, P0_grid, P3_grid, P4_grid = data_to_plot(filename='0.75_hyperdata_0_2400_V2')
print(np.unique(EPS_grid),FA_grid[-1])

# ------------------------------------------
# ------------------------------------------

cmap = 'gnuplot'

datasets = [
    (P0_grid, 'P0 (Initial Pool / Density)', 'inferno'),
    (P3_grid, 'P3 (Probability / Density)', 'inferno'),
    (P4_grid, 'P4 (Probability / Density)', 'inferno'),
]

for ax, (grid_data, title, cmap_name) in zip(axes[1], datasets):
  contour1 = ax.contourf(
      FA_grid, EPS_grid, grid_data, levels=50, cmap=cmap, vmin= 0 ,vmax= 1
  )
  ax.text(pos['x'], pos['y'], text_labels[count], fontsize=14,
          transform=ax.transAxes,
          ha=pos['ha'], va=pos['va'],
          bbox=dict(boxstyle="round,pad=0.23",
                    fc="white", ec="black", lw=0.6, alpha=1))
  count += 1

cbar = fig.colorbar(contour1, ax=axes[1],
                    fraction=0.025, pad=0.02, ticks=[0.0,0.25, 0.5,0.75, 1.0], format=tkr.FormatStrFormatter('%.2f'))
cbar.set_label('Outcome probability', rotation=270, fontsize=12, labelpad=22)

# # # Details
ax4.set_xlabel('Attack rate multiplier, ' r'$f_a$', fontsize=14)
ax5.set_xlabel('Attack rate multiplier, ' r'$f_a$', fontsize=14)
ax6.set_xlabel('Attack rate multiplier, ' r'$f_a$', fontsize=14)
#
ax0.set_title('Aphid overexploitation', fontsize=15)
ax1.set_title('Coexistence', fontsize=15)
ax3.set_title('Aphid outbreak', fontsize=15)
#
ax0.set_ylabel('Longevity Delay, ' r'$\varepsilon$', fontsize=15, rotation=90)
ax4.set_ylabel('Longevity Delay, ' r'$\varepsilon$', fontsize=15, rotation=90)
# # ------------------------------------------
ax7.axhline(y=1, color='black', linestyle='--', lw=0.8)
ax8.axhline(y=1, color='black', linestyle='--', lw=0.8)
ax9.axhline(y=1, color='black', linestyle='--', lw=0.8)


# Assuming reading from a standard HDF5 file:
filename = '0.75_hyperdata_0_2400_V2'
path = f'../Code/Phase_Diagram_eps_fa/{filename}.h5'
with h5py.File(path, 'r') as f:
    # Specify your parameter values based on the path: eps_0.100/fa_0.0500/mean

    group_path = 'eps_7.641/fa_1.8822/'

    # print_hdf5_contents(path)
    t_grid = np.array(f['t_grid']) if 't_grid' in f else np.arange(500)
    mean_data = np.array(f[group_path + '/mean'])  # Shape: (5, 500)

    # Check if SEM exists in the same group
    sem_path = group_path + '/sem'
    sem_data = np.array(f[sem_path]) if sem_path in f else None

    # State order assumed: [A, M, I, P, H] (Aphids, M..., I..., Parasitoids, Hyperparasitoids)
    A_mean = mean_data[0]
    P_mean = mean_data[3]
    H_mean = mean_data[4]

    A_sem = sem_data[0] if sem_data is not None else None
    P_sem = sem_data[3] if sem_data is not None else None
    H_sem = sem_data[4] if sem_data is not None else None

# --- Plotting ---
#
colors = ['#1E88E5','#004D40', '#D81B60']
ax7.plot(t_grid, A_mean, label='Aphids', color=colors[0])
ax7.plot(t_grid[::4], A_mean[::4], 'o',markersize = 2.5, color=colors[0])
if A_sem is not None:
  ax7.fill_between(
      t_grid, A_mean - A_sem, A_mean + A_sem, alpha=0.3, color=colors[0]
  )

# Parasitoids (P)
ax7.plot(t_grid, P_mean, label='Parasitoids', color=colors[1])
ax7.plot(t_grid[::15], P_mean[::15], '^', color=colors[1])
if P_sem is not None:
  ax7.fill_between(
      t_grid, P_mean - P_sem, P_mean + P_sem, alpha=0.3, color=colors[1]
  )

# Hyperparasitoids (H)
ax7.plot(t_grid, H_mean, label='Hyperparasitoids', color=colors[2])
ax7.plot(t_grid[::15], H_mean[::15], 's', color=colors[2])
if H_sem is not None:
  ax7.fill_between(
      t_grid, H_mean - H_sem, H_mean + H_sem, alpha=0.3, color=colors[2]
  )
#
#
filename = '0.75_hyperdata_0_2400_V2'
path = f'../Code/Phase_Diagram_eps_fa/{filename}.h5'
with h5py.File(path, 'r') as f:
    # Specify your parameter values based on the path: eps_0.100/fa_0.0500/mean

    group_path = 'eps_4.231/fa_1.0458/'

    # print_hdf5_contents(path)
    t_grid = np.array(f['t_grid']) if 't_grid' in f else np.arange(500)
    mean_data = np.array(f[group_path + '/mean'])  # Shape: (5, 500)

    # Check if SEM exists in the same group
    sem_path = group_path + '/sem'
    sem_data = np.array(f[sem_path]) if sem_path in f else None

    # State order assumed: [A, M, I, P, H] (Aphids, M..., I..., Parasitoids, Hyperparasitoids)
    A_mean = mean_data[0]
    P_mean = mean_data[3]
    H_mean = mean_data[4]

    A_sem = sem_data[0] if sem_data is not None else None
    P_sem = sem_data[3] if sem_data is not None else None
    H_sem = sem_data[4] if sem_data is not None else None


ax8.plot(t_grid, A_mean, label='Aphids', color=colors[0])
ax8.plot(t_grid[::4], A_mean[::4], 'o',markersize = 2.5, color=colors[0])
if A_sem is not None:
  ax8.fill_between(
      t_grid, A_mean - A_sem, A_mean + A_sem, alpha=0.3, color=colors[0]
  )

# Parasitoids (P)
ax8.plot(t_grid, P_mean, label='Parasitoids', color=colors[1])
ax8.plot(t_grid[::15], P_mean[::15], '^', color=colors[1])
if P_sem is not None:
  ax8.fill_between(
      t_grid, P_mean - P_sem, P_mean + P_sem, alpha=0.3, color=colors[1]
  )

# Hyperparasitoids (H)
ax8.plot(t_grid, H_mean, label='Hyperparasitoids', color=colors[2])
ax8.plot(t_grid[::15], H_mean[::15], 's', color=colors[2])
if H_sem is not None:
  ax8.fill_between(
      t_grid, H_mean - H_sem, H_mean + H_sem, alpha=0.3, color=colors[2]
  )

#
#
filename = '0.75_hyperdata_0_2400_V2'
path = f'../Code/Phase_Diagram_eps_fa/{filename}.h5'
with h5py.File(path, 'r') as f:
    # Specify your parameter values based on the path: eps_0.100/fa_0.0500/mean

    group_path = 'eps_2.256/fa_1.2847/'

    # print_hdf5_contents(path)
    t_grid = np.array(f['t_grid']) if 't_grid' in f else np.arange(500)
    mean_data = np.array(f[group_path + '/mean'])  # Shape: (5, 500)

    # Check if SEM exists in the same group
    sem_path = group_path + '/sem'
    sem_data = np.array(f[sem_path]) if sem_path in f else None

    # State order assumed: [A, M, I, P, H] (Aphids, M..., I..., Parasitoids, Hyperparasitoids)
    A_mean = mean_data[0]
    P_mean = mean_data[3]
    H_mean = mean_data[4]

    A_sem = sem_data[0] if sem_data is not None else None
    P_sem = sem_data[3] if sem_data is not None else None
    H_sem = sem_data[4] if sem_data is not None else None

# --- Plotting ---


ax9.plot(t_grid, A_mean, label='Aphids', color=colors[0])
line1, = ax9.plot(t_grid[::4], A_mean[::4], 'o',markersize = 2.5, color=colors[0],label='Aphids')
if A_sem is not None:
  ax9.fill_between(
      t_grid, A_mean - A_sem, A_mean + A_sem, alpha=0.3, color=colors[0]
  )

# Parasitoids (P)
ax9.plot(t_grid, P_mean, label='Parasitoids', color=colors[1])
line2, = ax9.plot(t_grid[::15], P_mean[::15], '^', color=colors[1],label='Parasitoids')
if P_sem is not None:
  ax9.fill_between(
      t_grid, P_mean - P_sem, P_mean + P_sem, alpha=0.3, color=colors[1]
  )

# Hyperparasitoids (H)
ax9.plot(t_grid, H_mean,  color=colors[2])
line3, = ax9.plot(t_grid[::15], H_mean[::15], 's', color=colors[2],label='Hyperparasitoids')
if H_sem is not None:
  ax9.fill_between(
      t_grid, H_mean - H_sem, H_mean + H_sem, alpha=0.3, color=colors[2]
  )


#
ax7.set_xlim(0,16*24)
ax8.set_xlim(0,16*24)
ax9.set_xlim(0,16*24)

ax7.set_xlabel(r"Simulation Time, $t$ [weeks]",fontsize = 15)
ax8.set_xlabel(r"Simulation Time, $t$ [weeks]",fontsize = 15)
ax9.set_xlabel(r"Simulation Time, $t$ [weeks]",fontsize = 15)
ax7.set_ylabel("Mean Population", fontsize=13)
#
#
ax7.text(pos['x'], pos['y'], text_labels[count], fontsize=14,
          transform=ax7.transAxes,
          ha=pos['ha'], va=pos['va'],
          bbox=dict(boxstyle="round,pad=0.23",
                    fc="white", ec="black", lw=0.6, alpha=1))
count+=1
ax8.text(pos['x'], pos['y'], text_labels[count], fontsize=14,
          transform=ax8.transAxes,
          ha=pos['ha'], va=pos['va'],
          bbox=dict(boxstyle="round,pad=0.23",
                    fc="white", ec="black", lw=0.6, alpha=1))
count+=1
ax9.text(pos['x'], pos['y'], text_labels[count], fontsize=14,
          transform=ax9.transAxes,
          ha=pos['ha'], va=pos['va'],
          bbox=dict(boxstyle="round,pad=0.23",
                    fc="white", ec="black", lw=0.6, alpha=1))
count+=1
# #--------------------------------------------------
# # Create a tuple of the axes
# axes = (ax1, ax2, ax3,ax4,ax5,ax6,ax7,ax8,ax9)
# for ax in axes:
#     ax.tick_params(axis='both', which='major', labelsize=12)
# ax7.set_yticks([1,10,100,1000])
# ax8.set_yticks([1,10,100,1000])
# ax9.set_yticks([1,10,100,1000])
#
# import matplotlib.ticker as ticker
# # from matplotlib.ticker import MaxNLocator
#
# # def time_rescale(x, pos):
# #     return f"{round(float(x /(24*7)),2)}"  # Use f"{x * 250:.1f}" if you have floating point labels
# # ax7.xaxis.set_major_formatter(ticker.FuncFormatter(time_rescale))
# # ax8.xaxis.set_major_formatter(ticker.FuncFormatter(time_rescale))
# # ax9.xaxis.set_major_formatter(ticker.FuncFormatter(time_rescale))
# #
#
#
from matplotlib.ticker import MultipleLocator, FuncFormatter

HOURS_PER_WEEK = 24

def time_rescale(x, pos):
    return f"{int(x / HOURS_PER_WEEK)}"

for ax in (ax7, ax8, ax9):
    xmin, xmax = ax.get_xlim()
    n_weeks = (xmax - xmin) / HOURS_PER_WEEK
    # if ax == ax7:
    # # Desired number of ticks
    #     target = 8
    # else:
    target = 5

    # Weeks between ticks
    step_weeks = max(1, int(np.ceil(n_weeks / target)))

    ax.xaxis.set_major_locator(MultipleLocator(step_weeks * HOURS_PER_WEEK))
    ax.xaxis.set_major_formatter(FuncFormatter(time_rescale))
#

# # After creating your plots...
fig.legend(handles =[line1, line2 ,line3],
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
plt.savefig('../Draft/V3/Fig_1.pdf', bbox_inches="tight")  #
