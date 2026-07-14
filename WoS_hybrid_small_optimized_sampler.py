import numpy as np
from numba import njit, prange      # used to speed things up with precompilation and parallelization
import time                         # used to time how long things take
import csv                          # used to open CSVs
import os                           # used to open CSVs
import matplotlib.pyplot as plt     # used for visualization of the geometry and the results

# Simulation parameters
n_walks = 10000         # how many walks to do
max_steps = 500000      # how many maximum steps per walk before timeout
tolerance = 0.005       # distance to Dirichlet boundary to consider "hit"

# Field sampling parameters (used to construct the grid of points where we want to sample the potential field)
sample_x_min = 35.05
sample_x_max = 35.20
sample_y_min = 10.06
sample_y_max = 10.20

sample_res_x = 30   # resolution, i.e. how many squares to create
sample_res_y = 28   

# Import CSVs containing the custom Dirichlet boundary information, and specify the x-coordinate for each vertical boundary
vertical_boundary_csvs = [
    {"path": "vertical_line_potential_3504.csv", "x": 35.04},
    {"path": "vertical_line_potential_3522.csv", "x": 35.22}
]

# Specify the resolution of the pre-computation grid, which is used to speed up the closest edge calculations during the simulation.
grid_res_x = 4000
grid_res_y = 3000

# Random walk parameters
rw_buffer = 0.005       # buffer used to convert a WoS to a random walk
rw_step_length = 0.003  # random walk step length (nothing to do with WoS)

# Geometric definition of the outer boundary, just the coordinates of the vertices in order (counter-clockwise)
outer_boundary = np.array([
    [0.0, 0.0], [35.0, 0.0], [35.0, 10.0], [37.5, 10.0], 
    [37.5, 10.3], [35.0, 10.3], [35.0, 25.0], [0.0, 25.0]
], dtype=np.float64)

# potential of each boundary (note only the ones which are Dirichlet boundaries matter, the others are just ignored, even if in the array)
outer_potentials = np.array([0, 0, 0, 1.0, 0, 0, 0, 0], dtype=np.float64)
# boundary types: 0=Dirichlet, 1=Neumann
outer_boundary_types = np.array([1, 1, 1, 0, 1, 1, 1, 0], dtype=np.int32)


def generate_hole_grid(x_min, x_max, y_min, y_max, hole_size, spacing_x, spacing_y):
    """
    Generates the square holes (or pores) so you don't have to manually define them point by point.
    x_min, x_max, y_min, and y_max are used to outline the area, 
    hole_size to specify the size (width) of each hole, 
    and spacing_x and spacing_y to specify the distance between holes in the x and y directions.
    """

    holes = []
    total_w = x_max - x_min
    total_h = y_max - y_min

    # check if any holes can be created given the width and height constraints
    if total_w < hole_size or total_h < hole_size:
        return holes

    # if spacing is 0, the step size is just the hole_size, this would give a grid of holes that are touching each other
    step_x = hole_size + spacing_x
    step_y = hole_size + spacing_y

    # calculate how many holes can fit in the given width and height
    num_x = 1 + int((total_w - hole_size) // step_x)
    num_y = 1 + int((total_h - hole_size) // step_y)

    # Combine all the corner coordinates of the holes into a list of arrays, each array is a coordinate of the hole corners in order (counter-clockwise), and the list is the collection of all holes in the grid.
    for i in range(num_x):
        for j in range(num_y):
            h_x_min = x_min + i * step_x
            h_x_max = h_x_min + hole_size
            h_y_min = y_min + j * step_y
            h_y_max = h_y_min + hole_size

            # this represents one hole, the four corners in order (counter-clockwise)
            coords = np.array([
                [h_x_min, h_y_min],
                [h_x_max, h_y_min],
                [h_x_max, h_y_max],
                [h_x_min, h_y_max],
            ])
            holes.append(coords)

    return holes

# Uses the function to generate a grid of holes in the specified area, using x_min, x_max, y_min, y_max, to outline the area, hole_size to specify the size (width) of each hole, and spacing_x and spacing_y to specify the distance between holes in the x and y directions.
holes = generate_hole_grid(
    x_min=35.1, x_max=35.17, y_min=10.1, y_max=10.16, hole_size=0.02, spacing_x=0.02, spacing_y=0
)


def get_edges(vertices, is_hole=False):
    """
    Function to get the edges and normals of a set of vertices (get the normals for reflecting Neumann boundary behavior later on, and the edges are just for distance calculations).
    """
    edges = []
    normals = []
    for i in range(len(vertices)):
        A = vertices[i]
        B = vertices[(i + 1) % len(vertices)]
        edges.append((A, B))

        AB = B - A
        if is_hole:
            n = np.array([-AB[1], AB[0]])
        else:
            n = np.array([AB[1], -AB[0]])
        normals.append(n / np.linalg.norm(n))

    return np.array(edges, dtype=np.float64), np.array(normals, dtype=np.float64)


def load_vertical_boundary_from_csv(path, x_override=None):
    """
    Load any predefinied custom dirichlet boundaries from CSV files for optimization purposes, each file should have columns: y_coordinate, potential, and optionally x_coordinate. If x_coordinate is not provided, the x value can be overridden by the 'x' key in the vertical_boundary_csvs list.
    """

    # get y coordinates, potentials for each point, and optionally x coordinates if provided in the CSV file
    ys, pots, xs_from_file = [], [], []

    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ys.append(float(row["y_coordinate"]))
            pots.append(float(row["potential"]))
            if "x_coordinate" in row and row["x_coordinate"] != "":
                xs_from_file.append(float(row["x_coordinate"]))

    # make sure there's a least two potential points provided, otherwise we can't form a line segment
    if len(ys) < 2:
        print(f"  Skipping '{path}': needs at least 2 rows to form a line.")
        return None

    # make sure boundary edges are sequential from bottom to top (this will usually be the case because of the way I generate the CSV files, but just in case)
    order = np.argsort(ys)
    ys = np.array(ys, dtype=np.float64)[order]
    pots = np.array(pots, dtype=np.float64)[order]

    # Check for a given x_override value, if not provided, check if the CSV file has an x_coordinate column, if neither is provided, raise an error. np.mean is used to collapse all the x values into a single value (they should be all the same anyways, but this is just a safety check in case the CSV file has some noise or errors).
    if x_override is not None:
        x_coord = x_override
    elif xs_from_file:
        x_coord = float(np.mean(xs_from_file))
    else:
        raise ValueError(f"No 'x' specified for '{path}' and no x_coordinate column found.")

    # total number of edges, -1 to prevent OBOE
    n_edges = len(ys) - 1

    # prepare np arrays to hold the edges and potentials
    edges = np.zeros((n_edges, 2, 2), dtype=np.float64)
    edge_potentials = np.zeros((n_edges, 2), dtype=np.float64)

    # mark the edges as dirichlet but with linear interpolation between the two points (tehnically not necessary but good to be precise), so we can use the same code for both the outer boundary and these vertical boundaries
    edge_types = np.full(n_edges, 2, dtype=np.int32)

    # technically this isn't necessary, and will be ignored during the actual calculation, it's only here so we don't run into array shape problems when we concatenate all the edges and normals together later on. Therefore, we set the normal vector to be (0,0).
    edge_normals = np.tile(np.array([0.0, 0.0]), (n_edges, 1))

    # go through each pair of points and create the edges and potentials for each segment, the x coordinate is fixed for all points, so we just use the same x value for both ends of the edge.
    for i in range(n_edges):
        edges[i, 0] = [x_coord, ys[i]]          # start point of the edge
        edges[i, 1] = [x_coord, ys[i + 1]]      # end point of the edge
        edge_potentials[i, 0] = pots[i]         # potential at the start point
        edge_potentials[i, 1] = pots[i + 1]     # potential at the end point

    print(f"  Loaded '{path}': x={x_coord}, {len(ys)} points -> {n_edges} edges.")
    return edges, edge_potentials, edge_types, edge_normals, x_coord

# ==========================================
# ASSEMBLE ALL BOUNDARY GEOMETRY
# ==========================================

# first we get all the edges and normals for the outer boundary
outer_edges, outer_norms = get_edges(outer_boundary, is_hole=False)

# initialize lists to hold all edges, potentials, types, and normals for the entire scene (outer boundary, holes, and any vertical boundaries), and add the outer boundary first to them.
all_edges_list = [outer_edges]
all_potentials_list = [np.column_stack([outer_potentials, outer_potentials])] # for outer boundaries, the potential does not change from the start to the end of the edge, so we repeat the potentials twice for the beginning and end; as opposed to the vertical boundaries where the potential can change linearly from the start to the end of the edge
all_types_list = [outer_boundary_types]
all_normals_list = [outer_norms]

# second we get all the edges and normals for each hole, and add them to the lists as well. The holes are all Neumann boundaries, so we set their potentials to 0 and their types to 1. In this case, the potentials are ignored anyways.
for hole_geo in holes:
    h_edges, h_norms = get_edges(hole_geo, is_hole=True)
    all_edges_list.append(h_edges)
    all_normals_list.append(h_norms)
    all_potentials_list.append(np.zeros((len(h_edges), 2), dtype=np.float64))   # potentials don't matter
    all_types_list.append(np.ones(len(h_edges), dtype=np.int32))                # all hole edges are reflecting Neumann boundaries

# lastly we load the vertical custom Dirichlet boundaries from the CSV file
vertical_boundary_x_positions = []
if vertical_boundary_csvs:  # they must exist, otherwise we don't need to load them
    print("Loading CSV-defined vertical Dirichlet boundaries...")

    # load each CSV separately
    for cfg in vertical_boundary_csvs:
        path = cfg["path"]
        x_override = cfg.get("x", None)     # check if the user provided an x_override value in the config, if not, we will check if the CSV file has an x_coordinate column, if neither is provided, we will raise an error.
        if not os.path.exists(path):
            print(f"  Warning: '{path}' not found, skipping.")      # just skip if we can't find the file, we don't want to crash the whole calculation just because one file is missing, we will proceed while ignoring this particular boundary
            continue

        # get all the needed lists from the csv loading function, use x_override if it exists
        result = load_vertical_boundary_from_csv(path, x_override)

        # finally add everything to the previously defined lists
        if result is not None:
            v_edges, v_potentials, v_types, v_normals, x_used = result
            all_edges_list.append(v_edges)
            all_potentials_list.append(v_potentials)
            all_types_list.append(v_types)
            all_normals_list.append(v_normals)
            vertical_boundary_x_positions.append(x_used)

# refactor the lists into np_arrays to make it easier to pass into the main loop later on
all_edges = np.vstack(all_edges_list)
all_potentials = np.vstack(all_potentials_list)
edge_types = np.concatenate(all_types_list)
all_normals = np.vstack(all_normals_list)

# define the spatial grid (precomputation) for the precomputation of closest edges and distances, we add a buffer around the entire scene to make sure we don't miss any edges that are close to the edge of the grid. The buffer is set to 1.0 units, but can be adjusted if needed.
buffer = 1.0
grid_x_min = np.min(all_edges[:, :, 0]) - buffer
grid_x_max = np.max(all_edges[:, :, 0]) + buffer
grid_y_min = np.min(all_edges[:, :, 1]) - buffer
grid_y_max = np.max(all_edges[:, :, 1]) + buffer

grid_dx = (grid_x_max - grid_x_min) / grid_res_x    # use the previously defined X and Y resolutions to calculate the grid spacing in the X and Y directions, this will be used to calculate the center of each grid cell later on
grid_dy = (grid_y_max - grid_y_min) / grid_res_y

# Note that this grid is going to stubbornly be rectangular irrespective of what the shape of the domain is, so a lot of computed squares will never be used in our geometry. However, given that the whole grid takes less than 3 seconds to compute, I thought this wasn't that much of an innefficiency.

# using Numba to speed things up with precompilation
@njit(fastmath=True)
def distance_to_scene_numba(px, py, edges):
    """
    Calculates the minimum Euclidean distance from a query point P(px, py) 
    to the closest edge in the scene, and returns that distance along with 
    the index of the closest edge.
    """

    # start with basically infinite distance and work our way down
    min_dist = 1e9
    # initialize the index of the closest edge to -1, which will be updated as we find closer edges
    min_idx = -1
    
    # loop through every edge in the master list of edges, and calculate the distance from the query point to each edge, keeping track of the minimum distance and the index of the closest edge
    for i in range(edges.shape[0]):
        # get the coordinates of the start point (A) and the end point (B)
        A_x, A_y = edges[i, 0, 0], edges[i, 0, 1]
        B_x, B_y = edges[i, 1, 0], edges[i, 1, 1]
        
        # calculate the vector (component by component) from A to B
        AB_x, AB_y = B_x - A_x, B_y - A_y
        # calculate the vector (component by component) from A to P, where P is the query point (px, py)
        AP_x, AP_y = px - A_x, py - A_y

        # project AP onto AB to determine how far along AB the closest point to P lies, and calculate the magnitude of the edge to prepare for the calculation of the scalar projection factor t.
        dot_product = AP_x * AB_x + AP_y * AB_y
        mag_sq = AB_x * AB_x + AB_y * AB_y

        # determine the scalar projection factor 't', which represents where the closest point lies relative to segment AB:
        # t = 0 means closest point is A, t = 1 means it's B, 0 < t < 1 is somewhere on the segment.
        if mag_sq == 0.0:
            t = 0.0  # Handle edge-case where segment is actually just a single point (A == B)
        else:
            # dot_product / mag_sq calculates the unconstrained projection factor, min(max(..., 0.0), 1.0) clamps 't' to the range [0.0, 1.0].
            # this makes it so that if the closest point is somewhere on the infinite line defined by the edge, but outside the segment, we will just use the closest endpoint instead.
            t = min(max(dot_product / mag_sq, 0.0), 1.0)

        # get closest point coordinates on the edge segment using the scalar projection factor 't', and calculate the Euclidean distance from the query point P to this closest point.
        closest_x = A_x + t * AB_x
        closest_y = A_y + t * AB_y
        dist = np.sqrt((px - closest_x)**2 + (py - closest_y)**2)

        # if the distance is smaller than what we've seen so far, update the minimum distance and the index of the closest edge
        if dist < min_dist:
            min_dist = dist
            min_idx = i
    return min_dist, min_idx

@njit(fastmath=True, parallel=True)
def precompute_closest_edge_grid(x_min, dx, y_min, dy, res_x, res_y, edges):
    """
    Precomputes the closest edge and distance to that edge for each cell in a spatial grid.
    """
    # initialize the grid indices and distances arrays, which will hold the index of the closest edge and the distance to that edge for each grid cell
    grid_idx = np.zeros((res_x, res_y), dtype=np.int32)
    grid_dist = np.zeros((res_x, res_y), dtype=np.float64)

    # for each grid cell, calculate the center point and find the closest edge and distance to that point using the distance_to_scene_numba function. We use prange to parallelize the outer loop over the x-axis, which allows multiple threads to compute different columns of the grid simultaneously, speeding up the precomputation.
    for i in prange(res_x):
        for j in range(res_y):
            px = x_min + (i + 0.5) * dx     # center x coordinate
            py = y_min + (j + 0.5) * dy     # center y coordinate
            min_dist, min_idx = distance_to_scene_numba(px, py, edges)
            grid_idx[i, j] = min_idx        # add the closest edge index to the grid index array
            grid_dist[i, j] = min_dist      # add the closest distance corresponding to the edge to the grid distance array
    return grid_idx, grid_dist


# carry out the actual precomputation using the function above
print(f"Precomputing {grid_res_x}x{grid_res_y} spatial grid...")
t0 = time.time()    # track how long it takes
edge_lookup_grid, dist_lookup_grid = precompute_closest_edge_grid(
    grid_x_min, grid_dx, grid_y_min, grid_dy, grid_res_x, grid_res_y, all_edges
)
print(f"Grid computed in {time.time() - t0:.2f} seconds.")


# little function to check if any given point is inside any of the holes
def is_in_hole(px, py, holes):
    for hole in holes:
        x_min, y_min = np.min(hole, axis=0)
        x_max, y_max = np.max(hole, axis=0)
        if x_min <= px <= x_max and y_min <= py <= y_max:
            return True
    return False


# ==========================================
# PARALLEL MONTE CARLO SOLVER
# ==========================================
@njit(fastmath=True, parallel=True)
def run_simulation(n_walks, max_steps, start_px, start_py, edges, 
                   potentials, types, normals, tol, rw_buf, rw_step,
                   grid_idx, grid_dist, g_x_min, g_dx, 
                   g_y_min, g_dy, g_res_x, g_res_y):

    """
    This is the main looped function, and it is where the actual Monte Carlo simulation takes place. It is JIT-compiled and parallelized using Numba to speed up the computation. Each walk is independent, so we can run them in parallel using prange. The function takes in all the necessary parameters, including the number of walks, maximum steps, starting position, edges, potentials, types, normals, tolerance, random walk buffer and step size, and the precomputed grid information.
    """

    # initialize arrays to hold the recorded potentials and the number of steps taken for each walk, which will be returned at the end of the simulation.
    recorded_potentials = np.zeros(n_walks, dtype=np.float64)
    steps_taken = np.zeros(n_walks, dtype=np.int32)

    neighborhood_thresh = 2.0 * max(g_dx, g_dy)

    # this loop runs multiple walks, for a total of n_walks walks
    for k in prange(n_walks):
        # Unpack variables to scalars immediately (bypasses Numba array allocation overhead)
        px, py = start_px, start_py
        finished = False

        # this loop runs one walk for a maximum of max_steps
        for i in range(max_steps):
            # we first convert the point coordinates into grid indices, and then clamp them to make sure they are within the bounds of the grid. This is done to ensure that we don't go out of bounds when accessing the precomputed grid arrays.
            idx_x = int((px - g_x_min) / g_dx)
            idx_y = int((py - g_y_min) / g_dy)

            idx_x = max(0, min(g_res_x - 1, idx_x))
            idx_y = max(0, min(g_res_y - 1, idx_y))

            # find the coordinates of the center of the current grid cell
            cx = g_x_min + (idx_x + 0.5) * g_dx
            cy = g_y_min + (idx_y + 0.5) * g_dy

            # calculate the distance from the point in the grid cell to the center of the grid cell
            dist_to_center = np.sqrt((px - cx)**2 + (py - cy)**2)
            
            # Use the triangle inequality to extract a conservative minimum distance to any wall.
            # lower_bound_dist represents a radius guaranteed to be completely clear of geometry.
            lower_bound_dist = grid_dist[idx_x, idx_y] - dist_to_center

            # this if/else chooses to walk in WoS or randomly
            if lower_bound_dist > neighborhood_thresh:
                """
                if the lower bound distance is greater than the neighborhood threshold, we can safely use the Walk on Spheres (WoS) method to take a larger step. We randomly choose an angle and move the point in that direction by the lower bound distance, which is guaranteed to be clear.
                """
                angle = np.random.uniform(0.0, 2.0 * np.pi)
                px += np.cos(angle) * lower_bound_dist
                py += np.sin(angle) * lower_bound_dist
            else:
                """
                otherwise, we need to do a more careful check of the nearby edges to find the closest one and determine how to move the point. 
                We initialize the distance to a large value and the closest edge index to -1, which will be updated as we find closer edges. 
                This is the same logic as in the distance_to_scene_numba function, but we are only checking the edges in the neighboring grid cells to save time.
                """
                dist = 1e9
                closest_edge_idx = -1
                
                # Manual unique check array to prevent re-testing the exact same edge
                checked_edges_1, checked_edges_2, checked_edges_3 = -1, -1, -1

                # loop over the neighboring (3x3) grid cells to find the closest edge to the point
                for dx_idx in range(-1, 2):
                    for dy_idx in range(-1, 2):
                        # find the indices of all the neighbouring grid cells (including the current one) and clamp them to make sure they are within the bounds of the grid.
                        nx = max(0, min(g_res_x - 1, idx_x + dx_idx))
                        ny = max(0, min(g_res_y - 1, idx_y + dy_idx))
                        edge_idx = grid_idx[nx, ny]

                        # skip the edge if it has already been processed
                        if edge_idx == checked_edges_1 or edge_idx == checked_edges_2 or edge_idx == checked_edges_3:
                            continue
                            
                        # Shift the basic history to ensure we check unique edges mostly
                        checked_edges_3 = checked_edges_2
                        checked_edges_2 = checked_edges_1
                        checked_edges_1 = edge_idx

                        # same logic as before
                        A_x, A_y = edges[edge_idx, 0, 0], edges[edge_idx, 0, 1]
                        B_x, B_y = edges[edge_idx, 1, 0], edges[edge_idx, 1, 1]

                        AB_x, AB_y = B_x - A_x, B_y - A_y
                        AP_x, AP_y = px - A_x, py - A_y

                        dot_product = AP_x * AB_x + AP_y * AB_y
                        mag_sq = AB_x * AB_x + AB_y * AB_y

                        t = 0.0 if mag_sq == 0.0 else min(max(dot_product / mag_sq, 0.0), 1.0)

                        closest_x = A_x + t * AB_x
                        closest_y = A_y + t * AB_y
                        d = np.sqrt((px - closest_x)**2 + (py - closest_y)**2)

                        if d < dist:
                            dist = d
                            closest_edge_idx = edge_idx


                # get the type of the closest edge, and the coordinates of its endpoints A and B
                b_type = types[closest_edge_idx]
                A_x, A_y = edges[closest_edge_idx, 0, 0], edges[closest_edge_idx, 0, 1]
                B_x, B_y = edges[closest_edge_idx, 1, 0], edges[closest_edge_idx, 1, 1]

                # if the boundary is a Dirichlet boundary (either directly or linearly interpolated)
                if b_type == 0 or b_type == 2:
                    # if the distance is less than or equal to the tolerance
                    if dist <= tol:
                        if b_type == 0:
                            # if the boundary is a Dirichlet boundary, we can just record directly the potential at the closest edge
                            recorded_potentials[k] = potentials[closest_edge_idx, 0]
                        else:
                            # otherwise, if the boundary is a linearly interpolated Dirichlet boundary, we need to do the actual linear interpolation
                            AB_x, AB_y = B_x - A_x, B_y - A_y
                            AP_x, AP_y = px - A_x, py - A_y
                            dot_product = AP_x * AB_x + AP_y * AB_y
                            mag_sq = AB_x * AB_x + AB_y * AB_y
                            t = 0.0 if mag_sq == 0.0 else min(max(dot_product / mag_sq, 0.0), 1.0)
                            
                            pot_a = potentials[closest_edge_idx, 0]
                            pot_b = potentials[closest_edge_idx, 1]
                            recorded_potentials[k] = pot_a + t * (pot_b - pot_a)
                            
                        steps_taken[k] = i      # log the steps taken
                        finished = True         # conclude the walk
                        break
                    
                    # if we are not within the tolerance, we take a standard WoS step
                    angle = np.random.uniform(0.0, 2.0 * np.pi)
                    px += np.cos(angle) * dist
                    py += np.sin(angle) * dist

                # otherwise, if we get a reflecting boundary
                else: 
                    # if the distance is less than or equal to the random walk buffer, we do a reflecting random walk step
                    if dist <= rw_buf:
                        # do a random walk step blindly
                        angle = np.random.uniform(0.0, 2.0 * np.pi)
                        # save the coordinates where it landed, so we can reflect it if it is outside the wall
                        p_next_old_x = px + np.cos(angle) * rw_step
                        p_next_old_y = py + np.sin(angle) * rw_step

                        # calculate perpendicular projection point of this new position onto the edge
                        AB_x, AB_y = B_x - A_x, B_y - A_y
                        wall_norm_x, wall_norm_y = normals[closest_edge_idx, 0], normals[closest_edge_idx, 1]

                        dot_AP_AB = (p_next_old_x - A_x) * AB_x + (p_next_old_y - A_y) * AB_y
                        dot_AB_AB = AB_x * AB_x + AB_y * AB_y

                        t = 0.0
                        if dot_AB_AB > 0.0:
                            t = min(max(dot_AP_AB / dot_AB_AB, 0.0), 1.0)

                        p_proj_x = A_x + t * AB_x
                        p_proj_y = A_y + t * AB_y 

                        # vectorize the difference between the new position and the projection point
                        v_x = p_next_old_x - p_proj_x
                        v_y = p_next_old_y - p_proj_y

                        """
                        Now, we check if it is outside the wall by taking the dot product with the wall normal; since if the dot product is positive, it means the vector from the projection point to the new position is pointing in the same direction as the wall normal (which always points towards the illegal region, for a hole inwards, for a wall outwards), which indicates that the new position is in an illegal position (i.e. outside the wall).
                        """

                        if (v_x * wall_norm_x + v_y * wall_norm_y) > 0.0:
                            # if it is outside, reflect it across the wall by mirroring it over the projection point
                            px = 2.0 * p_proj_x - p_next_old_x
                            py = 2.0 * p_proj_y - p_next_old_y
                        else:
                            # otherwise, just accept the new position as it is
                            px = p_next_old_x
                            py = p_next_old_y
                    else:
                        # if we are outside the random buffer, we take a standard WoS step
                        angle = np.random.uniform(0.0, 2.0 * np.pi)
                        px += np.cos(angle) * dist
                        py += np.sin(angle) * dist

        # if the walker took too long, just add nan to the recorded potentials and set the steps taken to max_steps, this will be handled later when we calculate the average potential for each grid cell.
        if not finished:
            recorded_potentials[k] = np.nan
            steps_taken[k] = max_steps

    return recorded_potentials, steps_taken

# ==========================================
# RUN GRID SIMULATION & PLOTTING
# ==========================================
print(f"Running field simulation over {sample_res_x}x{sample_res_y} grid...")
t1 = time.time()

# generate coordinates for the center of each divided square
x_centers = np.linspace(sample_x_min, sample_x_max, sample_res_x)
y_centers = np.linspace(sample_y_min, sample_y_max, sample_res_y)

# 2D array to hold the averaged results for the colormap
potential_map = np.zeros((sample_res_y, sample_res_x))

# calculate total cells for the progress tracker
total_cells = sample_res_x * sample_res_y
cells_completed = 0

"""
Here, we loop over each cell in the grid, and for each cell, we run the Monte Carlo simulation starting from the center of that cell. We also check if the starting position is inside any of the holes, and if so, we skip that cell and set its potential to 0 (or np.nan). After running the simulation for each cell, we calculate the average potential from all successful walks (ignoring any walks that timed out) and store it in the potential_map array. We also print progress updates after each cell is computed.
"""
for j in range(sample_res_y):
    for i in range(sample_res_x):
        start_pos = np.array([x_centers[i], y_centers[j]], dtype=np.float64)
        
        # explicitly handle hole spawns
        if is_in_hole(start_pos[0], start_pos[1], holes):
            potential_map[j, i] = 0.0 # Or np.nan
            cells_completed += 1
            continue

        # run the simulation for this starting position
        final_potentials, steps = run_simulation(
            n_walks, max_steps, start_pos[0], start_pos[1], 
            all_edges, all_potentials, edge_types, all_normals, 
            tolerance, rw_buffer, rw_step_length,
            edge_lookup_grid, dist_lookup_grid, grid_x_min, grid_dx, grid_y_min, grid_dy, grid_res_x, grid_res_y
        )
        
        # calculate the average potential for this coordinate, ignoring timeouts
        valid_walks = ~np.isnan(final_potentials)
        success_walk_number = np.sum(valid_walks)
        
        if success_walk_number > 0:
            potential_map[j, i] = np.mean(final_potentials[valid_walks])
        else:
            potential_map[j, i] = 0.0 # fallback if all walks time out
            
        cells_completed += 1
        
        # update progress every time a cell completes, since we won't have a lot of cells in any case
        print(f"Computed cell {cells_completed} / {total_cells} (Row {j + 1}, Col {i + 1})")

print(f"Field simulation finished in {time.time() - t1:.2f} seconds.")

# Save only the voltage values to a CSV
csv_filename = "wos_potential_field.csv"
np.savetxt(csv_filename, potential_map, delimiter=",", fmt="%.6f")

print(f"Potential map saved as '{csv_filename}'")

# generate a matplotlib graph
print("Generating gradient map...")

plt.figure(figsize=(10, 8))

X, Y = np.meshgrid(x_centers, y_centers)
nonzero = potential_map[potential_map > 0]  # ignore 0V to avoid throwing off the color scale

if nonzero.size > 0:
    vmin = nonzero.min()
    vmax = nonzero.max()
else:
    vmin = potential_map.min()
    vmax = potential_map.max()

mesh = plt.pcolormesh(
    X,
    Y,
    potential_map,
    cmap="viridis",
    shading="auto",
    vmin=vmin,
    vmax=vmax
)

cbar = plt.colorbar(mesh)
cbar.set_label("Electric Potential (V)")

plt.title(
    f"WoS: Electric Potential Field\n"
    f"({sample_res_x}x{sample_res_y} resolution, {n_walks} walks/point)"
)

plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")
plt.axis("equal")

# save the output image to disk
image_filename = "wos_potential_field.png"
plt.savefig(image_filename, dpi=300, bbox_inches="tight")

print(f"Graph successfully saved as '{image_filename}'")