import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from matplotlib import rc

rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
rc('text', usetex=True)

#-----------------------
r = 0.28
gamma_ref = 1.81e-3
K = 3500
kappa = 1

T_DEV = 16.0               # mummy development time, parasitisation -> emergence (d)
T_A = 6.0                 # centre of the hyperparasitoid window (d)
beta_W = 1.0 / T_DEV        # M -> P (d^-1)
beta_M = 1.0 / (T_DEV - T_A)

Nscale = K
def betah(eps):
    return 1/(1.5*eps)
def betap(eps):
    return 1/(1*eps)
gamma_critical = betap(1) /K
print(f"gamma_critical: {gamma_critical:.4e}; gamma_ref: {gamma_ref:.4e}")

def c1_(gamma):
    return gamma * K /r
def c2_():
    return beta_W/r
def c3_(eps):
    return betap(eps)/r
def c4_(eps):
    return betah(eps)/r

def c5_(gamma):
    gammah = kappa * gamma
    return gammah * K /r
def c6_():
    return beta_M/r

def c1h_(eps):
    term1 = (c2_() + c3_(eps))**2 + c2_() * c3_(eps)
    discriminant = term1**2 + 4 * c2_() * c3_(eps) * (c2_() + c3_(eps))

    # Step 3: Solve for the positive root c_1^H
    c1_H = (term1 + np.sqrt(discriminant)) / (2 * c2_())
    return c1_H

print(f"c1_crit: {c1_(gamma_critical):.4f}, c1H_critical: {c1h_(1):.4f}")
#--------------------------------------------------------
# ============================================================
# Five-variable model
# ============================================================

def model(t, y, c1, c2, c3, c4, c5, c6):
    a, m, i, p, h = y

    da = a*(1 - a) - c1*a*p
    dm = c1*a*p - c2*m - c5*m*h
    di = c5*m*h - c6*i
    dp = c2*m - c3*p
    dh = c6*i - c4*h

    return [da, dm, di, dp, dh]


# ============================================================
# Initial conditions
# ============================================================

a0 = 3511 / Nscale
m0 = 114 / Nscale
p0 = 70 / Nscale
i0 = 0.0          # no infected parasitoids initially
h0 = 0.0/Nscale     # small seed of free hyperparasitoid


def equilibrium_full(c1, c2, c3):
    astar = c3/c1
    if c2 ==0:
        pstar = 0
    else:
        pstar = (c1- c3)/(c1**2 )

    mstar = c3 * (c1 - c3) / (c1 ** 2 * c2)
    return pstar, astar, mstar

# ============================================================
# Biological scenarios
# ============================================================

cases = [
    {
        "name": "Reference (weak hyperparasitism)",
        "betaP": 1,
        "gamma": 0.9 * gamma_critical,
        "betaH": betah(1),
        "kappa": 1,          # c5 = 0.1 * c1
    },
    {
        "name": "Real parasitism base",
        "betaP": 1,
        "gamma":  1.81e-3,
        "betaH": betah(1),
        "kappa": 1,
    },
    {
        "name": "Long-lived (low betaW)",
        "betaP": 4,
        "gamma": 1.81e-3,
        "betaH": betah(1),
        "kappa": 1,
    },
]

def add_arrow(line, position=None,num= None, direction='right', size=15, color=None):
    """
    add an arrow to a line.

    line:       Line2D object
    position:   x-position of the arrow. If None, mean of xdata is taken
    direction:  'left' or 'right'
    size:       size of the arrow in fontsize points
    color:      if None, line color is taken.
    """
    if color is None:
        color = line.get_color()

    xdata = line.get_xdata()
    ydata = line.get_ydata()
    n_points = len(xdata)

    # Option A: Automatically generate evenly spaced arrows
    if num is not None:
        if direction == 'right':
            indices = np.linspace(0, n_points - 2, num, dtype=int)
        else:
            indices = np.linspace(1, n_points - 1, num, dtype=int)

        for start_ind in indices:
            end_ind = start_ind + 1 if direction == 'right' else start_ind - 1
            _draw_single_arrow(line, xdata, ydata, start_ind, end_ind, size, color)


def _draw_single_arrow(line, xdata, ydata, start_ind, end_ind, size, color):
    """Helper function to safely draw an annotation arrow."""
    start_ind = np.clip(start_ind, 0, len(xdata) - 1)
    end_ind = np.clip(end_ind, 0, len(xdata) - 1)

    if start_ind == end_ind:
        return

    line.axes.annotate('',
                       xytext=(xdata[start_ind], ydata[start_ind]),
                       xy=(xdata[end_ind], ydata[end_ind]),
                       arrowprops=dict(arrowstyle="->", color=color),
                       size=size
                       )
def plot_streamlines(ax, c1, c2, c3, E2, color="gray"):

    # Phase-plane grid
    a_max = 1.25
    p_max = 0.4

    a_grid = np.linspace(-0.1, a_max, 500)
    p_grid = np.linspace(-0.1, p_max, 500)

    A, P = np.meshgrid(a_grid, p_grid)

    # Fix mummy density at its equilibrium value
    M = E2

    # Projected vector field (da/dt, dp/dt)
    U = A * (1 - A) - c1 * A * P
    V = c2 * M - c3 * P

    # Normalize arrows to emphasize direction
    speed = np.sqrt(U**2 + V**2)

    U_norm = U / (speed + 1e-10)
    V_norm = V / (speed + 1e-10)

    ax.streamplot(
        A, P,
        U_norm, V_norm,
        density=1.2,
        color=color,
        linewidth=0.8,
        arrowsize=1.0,
        minlength=0.1,
        maxlength=4.0,
        zorder=1
    )

fig = plt.figure(dpi=600, figsize=(10, 4))
subfigs = fig.subfigures(1,3, hspace=0, wspace=-4 * 0.01, width_ratios=[1, 1, 1])
ax1 = subfigs[0].subplots(1,1)
ax2 = subfigs[1].subplots(1,1)
ax3 = subfigs[2].subplots(1,1)
axes = [ax1, ax2, ax3]

t_span = (0, 100)
t_eval = np.linspace(*t_span, 12000)

for ax, case in zip(axes, cases):
    gammai = case["gamma"]
    print(gammai)
    eps = case["betaP"]
    c1,c2,c3 ,c4,c5,c6,c1h= c1_(gammai), c2_(), c3_(eps),c4_(eps),0,0,c1h_(eps)
    print(f"Case: {case['name']}, c1: {c1:.4f},c1H: {c1h:.4f}, c2: {c2:.4f}, c3: {c3:.4f}")

    E2 = equilibrium_full(c1, c2, c3)
    pp, ap, mp = E2
    print(f"E2: {E2}")

    y0 = [a0, m0, i0, p0, h0]
    # Small perturbation around coexistence
    # y_pert = E2 + np.array([0.01, 0, 0.005])
    # print(f"Case: {case['name']}, c1: {c1:.4f},c1H: {c1h:.4f}, c2: {c2:.4f}, c3: {c3:.4f}, E2: {E2}")
    # Numerical integration
    sol = solve_ivp(
        model, t_span, y0,
        args=(c1, c2, c3, c4, c5, c6),
        t_eval=t_eval,
        method="DOP853",
        rtol=1e-9, atol=1e-11,
    )

    # a, m, i, p, h = sol.y
    a = sol.y[0]
    p = sol.y[3]

    # plot_streamlines(
    #     ax, c1, c2, c3, mp,
    #     color="0.75"
    # )

    # Numerical trajectory on top
    line5, = ax.plot(
        a, p,
        color='k',
        lw=1.4, label= {"Trajectory"}, alpha =0.7

    )
    # add_arrow(line5, num=4, size=15)


    line4, = ax.plot(a0, p0, 's', color='m', mfc='none', label='Initial condition')
    line2, = ax.plot(1, 0, 'ro', label=r'$E_1$')
    line1, = ax.plot(0, 0, 'bo', label=r'$E_0$')
    line3, = ax.plot(ap, pp, '^', color='limegreen', label=r'$E_2$')

    ax.grid(True, which='both', linestyle='-', linewidth=0.5, alpha=0.7)


ax1.set_ylim(-0.01,0.125)
ax2.set_ylim(-0.01,0.125)
ax3.set_ylim(-0.01,0.3)
text_labels = [r'(\textbf{A})', r'(\textbf{B})', r'(\textbf{C})', r'(\textbf{D})', r'(\textbf{E})', r'(\textbf{F})', r'(\textbf{G})', r'(\textbf{H})', r'(\textbf{I})']
#

ax1.set_ylabel(r'Normalized parasitoid population, $p(t)$',fontsize= 12)
ax1.set_xlabel(r'Normalized aphid population, $a(t)$',fontsize= 12)
ax2.set_xlabel(r'Normalized aphid population, $a(t)$',fontsize= 12)
ax3.set_xlabel(r'Normalized aphid population, $a(t)$',fontsize= 12)


ax1.set_title(fr'$E_1$ Stable', fontsize=12)
ax2.set_title(fr'$E_2$ Stable', fontsize=12)
ax3.set_title(fr'$E_2$ Unstable', fontsize=12)

ax1.text(-0.01, 0.12, text_labels[0], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))

ax2.text(-0.01, 0.12, text_labels[1], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))
ax3.text(-0.01, 0.29, text_labels[2], fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.23",
                  fc="white", ec="black", lw=0.6, alpha=1))


fig.legend(handles =[line1,line2,line3,line4,line5],
          loc='upper center',
          bbox_to_anchor=(0.5, 0.),
          frameon=True,
          fancybox=True,
          shadow=False,
          ncol=5,
           fontsize = 12)






plt.savefig('../Draft/V3/Fig_2.pdf', bbox_inches="tight")