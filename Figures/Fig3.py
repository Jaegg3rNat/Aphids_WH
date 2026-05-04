import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from matplotlib import rc


 #
# Overall Details
rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
rc('text', usetex=True)

# -----------------------
# Parameters (example)
# -----------------------
r = 0.345/24
K = 3000
betaW = 1/(30+20)
betaM = 1/(5*24)
gamma_critico  =  betaW/ K
c3 = betaW/r
c2 = betaM/r


betaH = 1/(45+20)
c4 =betaH/r



# -----------------------
# Initial condition for trajectory
# -----------------------
x0 = 2500/3000  # input variable
z0 = 60/3000   # input variable
h0 = 8/3000
m0= 90/3000

print(f'c3 = {c3}')
# -----------------------
# Vector field
# -----------------------
# def fa(x,z,c1):
#     return x* (1-x) -c1 * x* z
#
# def fw(z,m,c2,c3):
#     return c2 * m - c3* z
# (c2* c4)/c5 - c3* w
# def fh(h,m,c4,c5):
#     return c5 *h* m - c4* h
#
# def fm(x,z,h,m,c1,c2,c5):
#     return c1 *x *z  -c2 *m -c5 *m *h
# def vector_field(t, state):
#     x, z ,h ,m= state
#     return [fa(x,z,c1), fw(z,m,c2,c3), fh(h,m,c4,c5),fm(x,z,h,m,c1,c2,c5)]
# def stop_event(t, y):
#     x, z,h ,m= y
#     return z - 0.00001  # trigger when x = 0.001

def f(x, z,c1):
    return x* (1-x) -c1 * x* z

def g(x, z,c1):
    return (c1 *x* z)/(c2 + c5 *100/3000) - c3* z
def vector_field(t, state):
    x, z = state
    return [f(x, z,c1), g(x, z,c1)]
def stop_event(t, y):
    x, z = y
    return z - 0.00001  # trigger when x = 0.001

stop_event.terminal = True   # stop integration when event occurs
stop_event.direction = -1    # only trigger when crossing downward (optional)



fig = plt.figure( figsize=(10, 4))
subfigs = fig.subfigures(1,3, hspace=0, wspace=-4 * 0.01, width_ratios=[1, 1, 1])
ax1 = subfigs[0].subplots(1,1)
ax2 = subfigs[1].subplots(1,1)
ax3 = subfigs[2].subplots(1,1)


# t_span = [0, 50]  # integration time
# sol = solve_ivp(vector_field, t_span, [x0, z0,h0,m0], t_eval=np.linspace(t_span[0], t_span[1], 10000),events=stop_event)
# a_pop = sol.y[0]
# w_pop = sol.y[1]
# h_pop = sol.y[2]
# ax1.plot(sol.t, a_pop, 'b-', lw=1, label=r'$a(t)$')
# ax1.plot(sol.t, w_pop, 'r-', lw=1, label=r'$w(t)$')
# ax1.plot(sol.t, h_pop, 'g-', lw=1, label=r'$h(t)$')
# ax1.set_xlabel('Time (days)', fontsize=12)
# ax1.set_ylabel('Normalized Population', fontsize=12)
# print(f'Final state at t=50: a={a_pop[-1]*3000:.4f}, w={w_pop[-1]*3000:.4f}, h={h_pop[-1]*3000:.4f}')

# Grid
# -----------------------
x = np.linspace(-0.01, 1.2, 500)
z = np.linspace(0,1, 500)
m = np.linspace(0,1, 500)
X, Z = np.meshgrid(x, z)

def field(X,Z,c1):
    Fx = f(X, Z,c1)
    Gz = g(X, Z,c1)
    return Fx, Gz

gamma = 10* gamma_critico
c1 = gamma * K /r
gammaH = 0.01*gamma
c5 =  gammaH *K/r
Fx, Gz = field(X,Z,c1)
ax1.streamplot(X, Z, Fx, Gz, density=1.5, linewidth=0.5, arrowsize=1, color = 'orange')
t_span = [0, 100]  # integration time
sol = solve_ivp(vector_field, t_span, [x0, z0], t_eval=np.linspace(t_span[0], t_span[1], 10000))
# Trajectory
ax1.plot(sol.y[0], sol.y[1], 'k-', lw=1, label=f"Trajectory from ({x0},{z0})")
ax1.set_ylim(-0.01,0.4)
ax1.set_xlim(-0.05,1.2)
ax1.plot(1,0, 'ro', label=r'$E_1$')
ax1.plot(0,0, 'bo', label=r'$E_0$')
ax1.plot(x0,z0, 's', color = 'm',mfc = 'none', label='Initial condition')
#
#
# # # -----------------------
gamma = 10* gamma_critico
c1 = gamma * K /r
gammaH = gamma
c5 =  1*gammaH *K/r
Fx, Gz = field(X,Z,c1)
ax2.streamplot(X, Z, Fx, Gz, density=1.5, linewidth=0.5, arrowsize=1, color = 'orange')
t_span = [0, 100]  # integration time
sol = solve_ivp(vector_field, t_span, [x0, z0], t_eval=np.linspace(t_span[0], t_span[1], 10000))
# Trajectory
ax2.plot(sol.y[0], sol.y[1], 'k-', lw=1, label=f"Trajectory from ({x0},{z0})")
ax2.set_ylim(-0.01,0.4)
ax2.set_xlim(-0.05,1.2)
ax2.plot(1,0, 'ro', label=r'$E_1$')
ax2.plot(0,0, 'bo', label=r'$E_0$')
ax2.plot(x0,z0, 's', color = 'm',mfc = 'none', label='Initial condition')
# # # -----------------------
gamma = 10* gamma_critico
c1 = gamma * K /r
gammaH = 20*gamma
c5 =  gammaH *K/r
Fx, Gz = field(X,Z,c1)
ax3.streamplot(X, Z, Fx, Gz, density=1.5, linewidth=0.5, arrowsize=1, color = 'orange')
t_span = [0, 100]  # integration time
sol = solve_ivp(vector_field, t_span, [x0, z0], t_eval=np.linspace(t_span[0], t_span[1], 10000))
# Trajectory
ax3.plot(sol.y[0], sol.y[1], 'k-', lw=1, label=f"Trajectory from ({x0},{z0})")
ax3.set_ylim(-0.01,0.4)
ax3.set_xlim(-0.05,1.2)
ax3.plot(1,0, 'ro', label=r'$E_1$')
ax3.plot(0,0, 'bo', label=r'$E_0$')
ax3.plot(x0,z0, 's', color = 'm',mfc = 'none', label='Initial condition')
#
#
#
#
# ax1.set_ylabel(r'Normalized Wasp population, $w(t)$',fontsize= 12)
# ax1.set_xlabel(r'Normalized Aphid population, $a(t)$',fontsize= 12)
# ax2.set_xlabel(r'Normalized Aphid population, $a(t)$',fontsize= 12)
# ax3.set_xlabel(r'Normalized Aphid population, $a(t)$',fontsize= 12)
#
# ax1.set_title(r'$c_1 = 0.23; c_3 = 2.31$', fontsize=12)
# ax2.set_title(r'$c_1 = 5.79; c_3 = 2.31$', fontsize=12)
# ax3.set_title(r'$c_1 = 23.18; c_3 = 2.31$', fontsize=12)
#
#
# # After creating your plots...
# fig.legend(handles =[line1,line2,line3,line4,line5],
#           loc='upper center',
#           bbox_to_anchor=(0.5, 0.),
#           frameon=True,
#           fancybox=True,
#           shadow=False,
#           ncol=5,
#            fontsize = 12)
#
plt.savefig('../Draft/V1/Fig_3.pdf', bbox_inches="tight")  #
plt.show()