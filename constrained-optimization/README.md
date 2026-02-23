# Constrained Optimization

Visualizations for understanding Lagrange multipliers.

**Problem:** Maximize f(x,y) = xy subject to x² + y² = 1

## Scripts

### `lagrange_multiplier.py`
Contour plot of f with the constraint circle, and a zoomed view showing that ∇f and ∇g are parallel at the optimum.

### `non_parallel_gradients.py`
Decomposes ∇f into normal and tangent components at three points along the constraint. Shows how the tangent component vanishes at the optimum — the condition that makes ∇f ∥ ∇g.

## Usage

```
python lagrange_multiplier.py          # display
python lagrange_multiplier.py --save   # save PNGs

python non_parallel_gradients.py
python non_parallel_gradients.py --save
```
