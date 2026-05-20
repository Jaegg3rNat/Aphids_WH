import os
import numpy as np
import matplotlib.pyplot as plt
import h5py
from matplotlib import rc
from matplotlib.colors import ListedColormap, BoundaryNorm


eps = np.arange(0,205,5)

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
# Begin figure
 #
# Overall Details
rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
rc('text', usetex=True)
fig, (ax1,ax2) = plt.subplots(1, 2,figsize = (9,3.2), constrained_layout=True,dpi = 900)




# Use extent so axes match eps and gamma values
# colors = ['#ffe393', 'lightblue', '#ab3e8f', '#d3a5ff']
# colors = ['#056875','#50C2E5','#D46600','#C9495E']
colors = ['#EFCBA2','#FFB6C1','#ab3e8f','#50C2E5']
colors = ['#E3D5B8','#3E5C9A','#8EA786','#C96B5C']
cmap = ListedColormap(colors)
bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]  # 4 regions
norm = BoundaryNorm(bounds, cmap.N)

###########################
###########################
data2 = collect_rho_dataset2(eps,'Phase_DiagramG_sweepH0')
eps_vals, gamma_vals, rho_matrix1, rho_matrix2, rho_matrix3 ,rho_matrix4= build_rho_matrices(data2)
# Stack into a single array of shape (4, Ny, Nx)
rho_stack = np.stack([rho_matrix1, rho_matrix4, rho_matrix2, rho_matrix3], axis=0)
phase_map = np.argmax(rho_stack, axis=0)  # shape (Ny, Nx)

pm = ax1.imshow(
    phase_map,
    origin='lower',
    extent=[ gamma_vals.min(), gamma_vals.max(),eps_vals.min(), eps_vals.max()],
    aspect='auto',
    cmap=cmap,
    norm=norm  # good for discrete regions
)
ax1.set_xlim(gamma_vals[1], gamma_vals[-1])

#########################################################################
#########################################################################

from scipy.interpolate import RegularGridInterpolator

# 1. Create a finer grid for eps and gamma
eps_fine = np.linspace(eps_vals.min(), eps_vals.max(), 2000)   # increase for smoother lines
gamma_fine = np.linspace(gamma_vals[1], gamma_vals.max(), 2000)

# Use 'xy' indexing so that GAMMA varies along columns, EPS along rows
GAMMA, EPS = np.meshgrid(gamma_fine, eps_fine)

# 2. Interpolate each ρ matrix (rho_stack shape is [4, Ny, Nx],
#    with Ny = len(eps_vals), Nx = len(gamma_vals))
interp_rhos = []
for i in range(rho_stack.shape[0]):
    interp = RegularGridInterpolator(
        (eps_vals, gamma_vals),   # original axes
        rho_stack[i],             # 2D array
        bounds_error=True,
        fill_value=None           # or np.nan; 'None' extrapolates linearly
    )
    # Points must be (eps, gamma) pairs
    pts = np.column_stack((EPS.ravel(), GAMMA.ravel()))
    rho_fine = interp(pts).reshape(EPS.shape)
    interp_rhos.append(rho_fine)

# 3. Build new discrete phase map on the fine grid
interp_rhos = np.stack(interp_rhos, axis=0)     # shape (4, fine_Ny, fine_Nx)
phase_fine = np.argmax(interp_rhos, axis=0)     # integer 0..3

# 4. Plot smooth contours at the boundaries (0.5, 1.5, 2.5)
# ax1.contour(GAMMA, EPS, phase_fine,
#             levels=[0.5, 1.5, 2.5],
#             colors='black',        # or e.g. ['white','white','white']
#             linewidths=1.5)
#########################################################################
#########################################################################



###########################
###########################
data2 = collect_rho_dataset2(eps,'Phase_DiagramG_sweepH')
eps_vals, gamma_vals, rho_matrix1, rho_matrix2, rho_matrix3 ,rho_matrix4= build_rho_matrices(data2)
# Stack into a single array of shape (4, Ny, Nx)
rho_stack = np.stack([rho_matrix1, rho_matrix4, rho_matrix2, rho_matrix3], axis=0)
phase_map = np.argmax(rho_stack, axis=0)  # shape (Ny, Nx)

pm = ax2.imshow(
    phase_map,
    origin='lower',
    extent=[ gamma_vals.min(), gamma_vals.max(),eps_vals.min(), eps_vals.max()],
    aspect='auto',
    cmap=cmap,
    norm=norm  # good for discrete regions
)
ax2.set_xlim(gamma_vals[1], gamma_vals[-1])
from matplotlib import cm
cbar_ax = fig.add_axes([0.1, 1.03, 0.8, 0.03])  # Adjust as needed

cbar = fig.colorbar(
    cm.ScalarMappable(norm=norm, cmap=cmap),
    cax=cbar_ax,  # Use cax instead of ax
    orientation='horizontal'
)
cbar.set_label(
    '',
    fontsize=15, )
tick_labels = [r'$E_0$', r'$E_1$', r'$E_2$', r'$E_3$']
cbar.set_ticks(range(len(tick_labels))) # Garante que os ticks existam
cbar.set_ticklabels(tick_labels)
cbar.ax.tick_params(size=0, pad=-20)
#########################################################################
#########################################################################

# 2. Interpolate each ρ matrix (rho_stack shape is [4, Ny, Nx],
#    with Ny = len(eps_vals), Nx = len(gamma_vals))
interp_rhos = []
for i in range(rho_stack.shape[0]):
    interp = RegularGridInterpolator(
        (eps_vals, gamma_vals),   # original axes
        rho_stack[i],             # 2D array
        bounds_error=True,
        fill_value=None           # or np.nan; 'None' extrapolates linearly
    )
    # Points must be (eps, gamma) pairs
    pts = np.column_stack((EPS.ravel(), GAMMA.ravel()))
    rho_fine = interp(pts).reshape(EPS.shape)
    interp_rhos.append(rho_fine)

# 3. Build new discrete phase map on the fine grid
interp_rhos = np.stack(interp_rhos, axis=0)     # shape (4, fine_Ny, fine_Nx)
phase_fine = np.argmax(interp_rhos, axis=0)     # integer 0..3

# 4. Plot smooth contours at the boundaries (0.5, 1.5, 2.5)
# ax2.contour(GAMMA, EPS, phase_fine,
#             levels=[0.5, 1.5, 2.5],
#             colors='black',        # or e.g. ['white','white','white']
#             linewidths=1.5)
#########################################################################
#########################################################################


ax1.set_ylabel(r'Longevity delay, $\epsilon$',fontsize=14)
ax1.set_xlabel(r'Effective attack rate, $\gamma/100\gamma_c$',fontsize=14)
ax2.set_xlabel(r'Effective attack rate, $\gamma/100\gamma_c$',fontsize=14)


target = np.array([0.7,0.3])
tolerance = 0.05

def find_matching_region(data):
    region = []

    for mu, gammah, p0, p1, p2,p3 in data:
        p = np.array([p0, p1+p2, p3])
        dist = np.linalg.norm(abs(p - target))

        if dist <= tolerance:
            region.append((mu, gammah))

    return region
def find_matching_region2(data):
    region = []

    for mu, gammah, p0, p1, p2,p3 in data:
        p = np.array([p0, p3])
        dist = np.linalg.norm(abs(p - target))

        if dist <= tolerance:
            region.append((mu, gammah))

    return region
region = find_matching_region2(data2)
mu_val = [r[0] for r in region]
gamma_val = [r[1] for r in region]
line1 = ax2.scatter( gamma_val,mu_val,marker ='s',  color='red', label='CabbageHyper',alpha =0.6)

target = np.array([0.5, 0.2, 0.3])
tolerance = 0.05
region = find_matching_region(data2)
mu_val = [r[0] for r in region]
gamma_val = [r[1] for r in region]
line2 =ax2.scatter( gamma_val,mu_val, marker = '^', color='blue', label='MixHypers',alpha =0.6)

fig.legend(handles =[line1,line2],
          loc='upper center',
          bbox_to_anchor=(0.9, 0.98),
          frameon=True,
          fancybox=True,
          shadow=False,
          ncol=1,
           fontsize = 10)
plt.savefig('../Draft/V1/Fig_5.pdf', bbox_inches="tight")