import numpy as np
from numba import njit, prange
import time

n_walks = 10000
max_steps = 500000
tolerance = 0.005

start_x = 35.12
start_y = 10.12

grid_res_x = 4000
grid_res_y = 3000

outer_boundary = np.array([
    [0.0, 0.0], [35.0, 0.0], [35.0, 10.0], [37.5, 10.0], 
    [37.5, 10.3], [35.0, 10.3], [35.0, 25.0], [0.0, 25.0]
], dtype=np.float64)

def generate_hole_grid(x_min, x_max, y_min, y_max, hole_size, spacing_x, spacing_y):
    holes = []
    total_w = x_max - x_min
    total_h = y_max - y_min

    if total_w < hole_size or total_h < hole_size:
        return holes

    step_x = hole_size + spacing_x
    step_y = hole_size + spacing_y

    num_x = 1 + int((total_w - hole_size) // step_x)
    num_y = 1 + int((total_h - hole_size) // step_y)

    for i in range(num_x):
        for j in range(num_y):
            h_x_min = x_min + i * step_x
            h_x_max = h_x_min + hole_size
            h_y_min = y_min + j * step_y
            h_y_max = h_y_min + hole_size

            coords = np.array([
                [h_x_min, h_y_min],
                [h_x_max, h_y_min],
                [h_x_max, h_y_max],
                [h_x_min, h_y_max],
            ])
            holes.append(coords)
    return holes

holes = generate_hole_grid(
    x_min=35.1, x_max=35.17, y_min=10.1, y_max=10.16, hole_size=0.02, spacing_x=0.02, spacing_y=0
)

def get_edges(vertices):
    edges = []
    for i in range(len(vertices)):
        A = vertices[i]
        B = vertices[(i + 1) % len(vertices)]
        edges.append((A, B))
    return np.array(edges, dtype=np.float64)

outer_edges = get_edges(outer_boundary)
all_edges_list = [outer_edges]

for hole_geo in holes:
    h_edges = get_edges(hole_geo)
    all_edges_list.append(h_edges)

all_edges = np.vstack(all_edges_list)

buffer = 1.0
grid_x_min = np.min(all_edges[:, :, 0]) - buffer
grid_x_max = np.max(all_edges[:, :, 0]) + buffer
grid_y_min = np.min(all_edges[:, :, 1]) - buffer
grid_y_max = np.max(all_edges[:, :, 1]) + buffer

grid_dx = (grid_x_max - grid_x_min) / grid_res_x
grid_dy = (grid_y_max - grid_y_min) / grid_res_y

@njit(fastmath=True)
def distance_to_scene_numba(px, py, edges):
    min_dist = 1e9
    min_idx = -1
    
    for i in range(edges.shape[0]):
        A_x, A_y = edges[i, 0, 0], edges[i, 0, 1]
        B_x, B_y = edges[i, 1, 0], edges[i, 1, 1]
        
        AB_x, AB_y = B_x - A_x, B_y - A_y
        AP_x, AP_y = px - A_x, py - A_y

        dot_product = AP_x * AB_x + AP_y * AB_y
        mag_sq = AB_x * AB_x + AB_y * AB_y

        if mag_sq == 0.0:
            t = 0.0
        else:
            t = min(max(dot_product / mag_sq, 0.0), 1.0)

        closest_x = A_x + t * AB_x
        closest_y = A_y + t * AB_y
        dist = np.sqrt((px - closest_x)**2 + (py - closest_y)**2)

        if dist < min_dist:
            min_dist = dist
            min_idx = i
    return min_dist, min_idx

@njit(fastmath=True, parallel=True)
def precompute_closest_edge_grid(x_min, dx, y_min, dy, res_x, res_y, edges):
    grid_idx = np.zeros((res_x, res_y), dtype=np.int32)
    grid_dist = np.zeros((res_x, res_y), dtype=np.float64)

    for i in prange(res_x):
        for j in range(res_y):
            px = x_min + (i + 0.5) * dx
            py = y_min + (j + 0.5) * dy
            min_dist, min_idx = distance_to_scene_numba(px, py, edges)
            grid_idx[i, j] = min_idx
            grid_dist[i, j] = min_dist
    return grid_idx, grid_dist

edge_lookup_grid, dist_lookup_grid = precompute_closest_edge_grid(
    grid_x_min, grid_dx, grid_y_min, grid_dy, grid_res_x, grid_res_y, all_edges
)

def is_in_hole(px, py, holes):
    for hole in holes:
        x_min, y_min = np.min(hole, axis=0)
        x_max, y_max = np.max(hole, axis=0)
        if x_min <= px <= x_max and y_min <= py <= y_max:
            return True
    return False

@njit(fastmath=True)
def boundary_potential(x, y):
    return x**2 - y**2

@njit(fastmath=True, parallel=True)
def run_simulation(n_walks, max_steps, start_px, start_py, edges, tol,
                   grid_idx, grid_dist, g_x_min, g_dx, 
                   g_y_min, g_dy, g_res_x, g_res_y):

    recorded_potentials = np.zeros(n_walks, dtype=np.float64)
    steps_taken = np.zeros(n_walks, dtype=np.int32)

    neighborhood_thresh = 2.0 * max(g_dx, g_dy)

    for k in prange(n_walks):
        px, py = start_px, start_py
        finished = False

        for i in range(max_steps):
            idx_x = int((px - g_x_min) / g_dx)
            idx_y = int((py - g_y_min) / g_dy)

            idx_x = max(0, min(g_res_x - 1, idx_x))
            idx_y = max(0, min(g_res_y - 1, idx_y))

            cx = g_x_min + (idx_x + 0.5) * g_dx
            cy = g_y_min + (idx_y + 0.5) * g_dy

            dist_to_center = np.sqrt((px - cx)**2 + (py - cy)**2)
            lower_bound_dist = grid_dist[idx_x, idx_y] - dist_to_center

            if lower_bound_dist > neighborhood_thresh:
                angle = np.random.uniform(0.0, 2.0 * np.pi)
                px += np.cos(angle) * lower_bound_dist
                py += np.sin(angle) * lower_bound_dist
            else:
                dist = 1e9
                closest_x = px
                closest_y = py
                
                checked_edges_1, checked_edges_2, checked_edges_3 = -1, -1, -1

                for dx_idx in range(-1, 2):
                    for dy_idx in range(-1, 2):
                        nx = max(0, min(g_res_x - 1, idx_x + dx_idx))
                        ny = max(0, min(g_res_y - 1, idx_y + dy_idx))
                        edge_idx = grid_idx[nx, ny]

                        if edge_idx == checked_edges_1 or edge_idx == checked_edges_2 or edge_idx == checked_edges_3:
                            continue
                            
                        checked_edges_3 = checked_edges_2
                        checked_edges_2 = checked_edges_1
                        checked_edges_1 = edge_idx

                        A_x, A_y = edges[edge_idx, 0, 0], edges[edge_idx, 0, 1]
                        B_x, B_y = edges[edge_idx, 1, 0], edges[edge_idx, 1, 1]

                        AB_x, AB_y = B_x - A_x, B_y - A_y
                        AP_x, AP_y = px - A_x, py - A_y

                        dot_product = AP_x * AB_x + AP_y * AB_y
                        mag_sq = AB_x * AB_x + AB_y * AB_y

                        t = 0.0 if mag_sq == 0.0 else min(max(dot_product / mag_sq, 0.0), 1.0)

                        cx_temp = A_x + t * AB_x
                        cy_temp = A_y + t * AB_y
                        d = np.sqrt((px - cx_temp)**2 + (py - cy_temp)**2)

                        if d < dist:
                            dist = d
                            closest_x = cx_temp
                            closest_y = cy_temp

                if dist <= tol:
                    recorded_potentials[k] = boundary_potential(closest_x, closest_y)
                    steps_taken[k] = i
                    finished = True
                    break
                
                angle = np.random.uniform(0.0, 2.0 * np.pi)
                px += np.cos(angle) * dist
                py += np.sin(angle) * dist

        if not finished:
            recorded_potentials[k] = np.nan
            steps_taken[k] = max_steps

    return recorded_potentials, steps_taken


t1 = time.time()

start_pos = np.array([start_x, start_y], dtype=np.float64)

if is_in_hole(start_pos[0], start_pos[1], holes):
    final_potential = boundary_potential(start_pos[0], start_pos[1])
else:
    final_potentials, steps = run_simulation(
        n_walks, max_steps, start_pos[0], start_pos[1], 
        all_edges, tolerance, 
        edge_lookup_grid, dist_lookup_grid, grid_x_min, grid_dx, grid_y_min, grid_dy, grid_res_x, grid_res_y
    )
    
    valid_walks = ~np.isnan(final_potentials)
    success_walk_number = np.sum(valid_walks)
    
    if success_walk_number > 0:
        final_potential = np.mean(final_potentials[valid_walks])
    else:
        final_potential = 0.0 

print(f"{final_potential:.6f}")