"""
Lagrange Multipliers: Visualizing Constrained Optimization

Maximize f(x, y) = xy  subject to  g(x, y) = x^2 + y^2 = 1

Key idea: at the optimum, grad f = lambda * grad g,
meaning the level curve of f is tangent to the constraint curve.
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--save', action='store_true', help='Save figures to disk instead of showing')
args = parser.parse_args()
save_dir = os.path.dirname(os.path.abspath(__file__))

# --- Grid and functions ---
x = np.linspace(-1.5, 1.5, 400)
y = np.linspace(-1.5, 1.5, 400)
X, Y = np.meshgrid(x, y)

F = X * Y              # objective
G = X**2 + Y**2        # constraint

# --- Analytical solution ---
# grad f = (y, x), grad g = (2x, 2y)
# y = 2*lambda*x, x = 2*lambda*y  =>  lambda = +/-1/2
opt_max = np.array([[ 1/np.sqrt(2),  1/np.sqrt(2)],
                    [-1/np.sqrt(2), -1/np.sqrt(2)]])
opt_min = np.array([[ 1/np.sqrt(2), -1/np.sqrt(2)],
                    [-1/np.sqrt(2),  1/np.sqrt(2)]])
f_max, f_min = 0.5, -0.5

theta = np.linspace(0, 2 * np.pi, 300)
levels = np.linspace(-1.0, 1.0, 21)

# ---- Figure 1: Contour plot with constraint and optimal points ----
fig1, ax1 = plt.subplots(figsize=(8, 8))

cs = ax1.contour(X, Y, F, levels=levels, cmap='RdBu_r', alpha=0.6, linewidths=0.8)
ax1.clabel(cs, inline=True, fontsize=7, fmt='%.2f')
ax1.contour(X, Y, F, levels=[f_max], colors='blue', linewidths=2)
ax1.contour(X, Y, F, levels=[f_min], colors='red', linewidths=2)

ax1.plot(np.cos(theta), np.sin(theta), 'k-', linewidth=2.5, label=r'$x^2 + y^2 = 1$')
ax1.plot(*opt_max.T, 'bo', markersize=10, zorder=5, label=f'Max: $f = {f_max}$')
ax1.plot(*opt_min.T, 'rs', markersize=10, zorder=5, label=f'Min: $f = {f_min}$')

ax1.set(xlabel='$x$', ylabel='$y$',
        title=r'Maximize $f(x,y)=xy$ subject to $x^2+y^2=1$')
ax1.set_aspect('equal')
ax1.legend(fontsize=12)
ax1.grid(True, alpha=0.3)
fig1.tight_layout()

# ---- Figure 2: Gradient vectors at the optimum ----
fig2, ax2 = plt.subplots(figsize=(8, 8))

ax2.contour(X, Y, F, levels=levels, cmap='RdBu_r', alpha=0.3, linewidths=0.5)
ax2.contour(X, Y, F, levels=[f_max], colors='blue', linewidths=2, linestyles='--')
ax2.plot(np.cos(theta), np.sin(theta), 'k-', linewidth=2.5, label=r'$g: x^2+y^2=1$')

px, py = opt_max[0]
grad_f = np.array([py, px])        # (y, x)
grad_g = np.array([2*px, 2*py])    # (2x, 2y)

scale = 0.4
ax2.annotate('', xy=(px + scale*grad_f[0], py + scale*grad_f[1]), xytext=(px, py),
             arrowprops=dict(arrowstyle='->', color='blue', lw=2.5))
ax2.annotate('', xy=(px + scale*grad_g[0], py + scale*grad_g[1]), xytext=(px, py),
             arrowprops=dict(arrowstyle='->', color='green', lw=2.5))
ax2.plot(px, py, 'ko', markersize=8, zorder=5)

offset = 0.05
ax2.text(px + scale*grad_f[0] + offset, py + scale*grad_f[1] + offset,
         r'$\nabla f$', color='blue', fontsize=14, fontweight='bold')
ax2.text(px + scale*grad_g[0] + offset, py + scale*grad_g[1] + offset,
         r'$\nabla g$', color='green', fontsize=14, fontweight='bold')

ax2.set(xlabel='$x$', ylabel='$y$',
        title=r'$\nabla f = \lambda\,\nabla g$ at the optimum ($\lambda = 1/2$)')
ax2.set_aspect('equal')
ax2.set_xlim(-0.2, 1.8)
ax2.set_ylim(-0.2, 1.8)
ax2.legend(fontsize=12, loc='lower right')
ax2.grid(True, alpha=0.3)
fig2.tight_layout()

if args.save:
    fig1.savefig(os.path.join(save_dir, 'contour_plot.png'), dpi=150, bbox_inches='tight')
    fig2.savefig(os.path.join(save_dir, 'gradient_vectors.png'), dpi=150, bbox_inches='tight')
    print(f'Saved to {save_dir}')
else:
    plt.show()
