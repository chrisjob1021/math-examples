"""
Walk along the constraint circle showing gradient vectors at each point.
Decompose grad f into tangent and normal components.
The tangent component shrinks to zero at the optimum.

Maximize f(x,y) = xy subject to x^2 + y^2 = 1.
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

parser = argparse.ArgumentParser()
parser.add_argument('--save', action='store_true', help='Save figures to disk instead of showing')
args = parser.parse_args()
save_dir = os.path.dirname(os.path.abspath(__file__))

x = np.linspace(-1.6, 1.6, 500)
y = np.linspace(-1.6, 1.6, 500)
X, Y = np.meshgrid(x, y)
F = X * Y
theta = np.linspace(0, 2 * np.pi, 300)

fig, axes = plt.subplots(1, 3, figsize=(18, 7))

# Three points: before, at, and after the optimum
# At π/6 and π/3, grad f has non-zero normal AND tangent components
# so the decomposition is a genuine (non-degenerate) split.
sample_angles = [np.pi/6, np.pi/4, np.pi/3]
titles = [
    r'$\theta = 30°$: both components present' + '\n' + r'tangent component $\Rightarrow$ $f$ still increasing',
    r'$\theta = 45°$: tangent component vanishes' + '\n' + r'optimum — $\nabla f \parallel \nabla g$',
    r'$\theta = 60°$: both components present' + '\n' + r'tangent component reversed $\Rightarrow$ $f$ decreasing',
]
scale = 0.6

for ax, ang, title in zip(axes, sample_angles, titles):
    # Level curves
    ax.contour(X, Y, F, levels=np.arange(-0.5, 0.55, 0.1),
               cmap='coolwarm', linewidths=0.8, alpha=0.3)

    # Constraint circle
    ax.plot(np.cos(theta), np.sin(theta), 'k-', linewidth=2)

    # Point
    px, py = np.cos(ang), np.sin(ang)
    ax.plot(px, py, 'ko', markersize=8, zorder=5)

    # grad f = (y, x)
    gf = np.array([py, px])
    normal = np.array([px, py])
    tangent = np.array([-py, px])

    normal_comp = np.dot(gf, normal) * normal
    tangent_comp = np.dot(gf, tangent) * tangent

    # Full grad f (blue solid)
    ax.annotate('', xy=(px + scale*gf[0], py + scale*gf[1]), xytext=(px, py),
                arrowprops=dict(arrowstyle='->', color='blue', lw=2.5))
    ax.text(px + scale*gf[0] + 0.08, py + scale*gf[1] + 0.08,
            r'$\nabla f$', color='blue', fontsize=13, fontweight='bold')

    # Normal component (green dashed)
    if np.linalg.norm(normal_comp) > 0.01:
        ax.annotate('', xy=(px + scale*normal_comp[0], py + scale*normal_comp[1]),
                    xytext=(px, py),
                    arrowprops=dict(arrowstyle='->', color='green', lw=2, linestyle='--'))

    # Tangent component (red dashed)
    if np.linalg.norm(tangent_comp) > 0.01:
        ax.annotate('', xy=(px + scale*tangent_comp[0], py + scale*tangent_comp[1]),
                    xytext=(px, py),
                    arrowprops=dict(arrowstyle='->', color='red', lw=2, linestyle='--'))

    # Parallelogram guide lines (show normal + tangent = grad f)
    if np.linalg.norm(normal_comp) > 0.01 and np.linalg.norm(tangent_comp) > 0.01:
        # line from tip of normal comp to tip of grad f
        ax.plot([px + scale*normal_comp[0], px + scale*gf[0]],
                [py + scale*normal_comp[1], py + scale*gf[1]],
                color='red', lw=0.8, linestyle=':', alpha=0.5)
        # line from tip of tangent comp to tip of grad f
        ax.plot([px + scale*tangent_comp[0], px + scale*gf[0]],
                [py + scale*tangent_comp[1], py + scale*gf[1]],
                color='green', lw=0.8, linestyle=':', alpha=0.5)

    ax.set_xlim(-1.5, 2.0)
    ax.set_ylim(-1.3, 1.8)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2)
    ax.set_title(title, fontsize=11)

# Mark optimum with a star in middle panel
ox, oy = np.cos(np.pi/4), np.sin(np.pi/4)
axes[1].plot(ox, oy, 'k*', markersize=15, zorder=6)

# Shared legend
axes[0].plot([], [], 'b-', lw=2.5, label=r'$\nabla f$')
axes[0].plot([], [], 'g--', lw=2, label='normal (perp. to circle)')
axes[0].plot([], [], 'r--', lw=2, label='tangent (along circle)')
axes[0].legend(loc='lower left', fontsize=9, framealpha=0.9)

fig.suptitle(r'Decomposing $\nabla f$ into tangent and normal components along the constraint',
             fontsize=14, y=1.0)
fig.tight_layout()

if args.save:
    fig.savefig(os.path.join(save_dir, 'tangent_normal_decomposition.png'), dpi=150, bbox_inches='tight')
    print(f'Saved to {save_dir}')
else:
    plt.show()
