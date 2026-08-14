# Accelerated Walk-on-Spheres (WoS) 2D Laplace Solver

A high-performance, GPU/CPU-parallelized Monte Carlo simulator implementing the **Walk on Spheres (WoS)** algorithm in Python. This toolkit solves Laplace’s equation ($\nabla^2 V = 0$) in complex 2D domains featuring custom outer polygon geometries, internal porous grids (hole microstructures), and mixed Dirichlet and Neumann boundary conditions.

---

## Key Features

- **Spatial Grid Precomputation:** Precalculates distance fields and nearest boundary-edge lookups on a dense grid ($4000 \times 3000$) to significantly accelerate step-size determination.
- **Mixed Boundary Conditions:**
  - **Dirichlet Boundaries:** Constant voltages, linearly interpolated segments from CSV inputs, or analytical potential functions $V(x, y) = x^2 - y^2$.
  - **Neumann Boundaries:** Reflecting random walk boundary behavior with surface-normal projections for insulating outer walls or porous internal geometries.
- **Numba JIT & Parallelization:** Core loops, geometric projection functions, and Monte Carlo trajectory evaluations are precompiled with `@njit(fastmath=True, parallel=True)` for near-native execution speed.
- **Dynamic Geometry Generation:** Includes built-in utilities to generate rectangular micro-porous hole grids across configurable spatial extents.
- **Flexible Field Sampling & Visualization:** Compute single-point potentials or generate 2D scalar field potential maps exported as CSVs and high-resolution heatmaps.

---

## File Structure

```text
.
├── WoS_hybrid_small_optimized.py              # Single-point Monte Carlo simulation with mixed Dirichlet/Neumann boundaries
├── WoS_hybrid_small_optimized_sampler.py      # 2D Grid sampling simulation generating CSV data and potential heatmaps
├── WoS_hybrid_test.py                         # Simplified WoS solver using analytical Dirichlet boundary conditions
├── vertical_line_potential_3504.csv           # Boundary data for vertical line at x = 35.04
├── vertical_line_potential_3522.csv           # Boundary data for vertical line at x = 35.22
└── README.md                                  # Project documentation

```

---

## Input Data Format (`.csv`)

Custom vertical boundary potentials are loaded from CSV files. Columns expected:

| Column | Description |
| --- | --- |
| `y_coordinate` | $y$-position of the boundary vertex |
| `potential` | Electric potential (voltage) at that vertex |
| `x_coordinate` | *(Optional)* $x$-position of the boundary vertex |

---

## Installation & Requirements

Ensure you have Python 3.8+ installed. Install the required dependencies via `pip`:

```bash
pip install numpy numba matplotlib

```

---

## How to Run

### 1. Single Point Potential Evaluation

To compute the electric potential at a specific coordinate (e.g., $x = 35.12, y = 10.12$) use `WoS_hybrid_small_optimized.py`.

### 2. 2D Field Grid Simulation & Plotting

To evaluate the potential across a spatial region, save the data to `wos_potential_field.csv`, and render a heatmap image `wos_potential_field.png`, use `WoS_hybrid_small_optimized_sampler.py`.

### 3. Analytical Boundary Validation

To run the WoS solver against an analytical boundary condition $V(x, y) = x^2 - y^2$ just for a quick check, use `WoS_hybrid_test.py`.

---

## Configuration & Parameters

Key simulation parameters can be adjusted directly at the top of each script:

| Parameter | Default Value | Description |
| --- | --- | --- |
| `n_walks` | `10000` | Number of random walks per query point |
| `max_steps` | `500000` | Maximum allowed steps per walk before timeout |
| `tolerance` | `0.005` | Hit radius distance to Dirichlet boundaries |
| `grid_res_x`, `grid_res_y` | `4000`, `3000` | Resolution of the spatial precomputed distance lookup grid |
| `rw_buffer` | `0.005` | Boundary distance threshold to switch from WoS to step-by-step random walk |
| `rw_step_length` | `0.003` | Step length during reflecting Von Neumann random walk steps |

---

## Algorithm Overview

1. **Precomputation:** The domain bounding box is discretized into a fine grid. For each cell, the minimum distance to all scene edges and the index of the nearest edge are precomputed.
2. **Walk on Spheres (WoS):** From a start point, the largest valid sphere clear of any boundaries is determined using the triangle inequality on the lookup grid. The walker jumps to a uniform random point on this sphere.
3. **Boundary Interaction:**
* **Near Dirichlet Wall ($d \le \text{tolerance}$):** The walk terminates, recording the boundary potential.
* **Near Neumann Wall ($d \le \text{rw}_{\text{buffer}}$):** A fixed-length random step is taken. If the walker penetrates the wall, its position is mirrored back into the domain across the wall normal vector.


4. **Aggregation:** Trajectories are averaged across `n_walks` to estimate the potential $V(x, y)$.

Note: This project was supervised by Professor Samjid Mannan at King's College London in 2026.
