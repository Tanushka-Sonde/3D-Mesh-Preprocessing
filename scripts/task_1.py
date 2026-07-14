import trimesh
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def visualize_original_mesh(vertices, file_name, save_path, max_points=20000):
    """
    Displays a 3D scatter plot of the original mesh vertices using Matplotlib.
    Saves the plot to a file and then shows it.
    """
    print(f"Visualizing: {file_name} (Close plot window to continue...)")

    # --- Subsampling for Performance ---
    if len(vertices) > max_points:
        print(f"Info: Subsampling {len(vertices)} vertices to {max_points} for fast plotting.")
        indices = np.random.choice(len(vertices), max_points, replace=False)
        plot_vertices = vertices[indices]
    else:
        plot_vertices = vertices

    # --- Create 3D Plot ---
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Extract X, Y, Z
    x = plot_vertices[:, 0]
    y = plot_vertices[:, 1]
    z = plot_vertices[:, 2]

    # Scatter plot with color based on height
    ax.scatter(x, y, z, s=0.5, c=z, cmap='viridis')

    # --- Set Labels and Title ---
    ax.set_xlabel("X Axis")
    ax.set_ylabel("Y Axis")
    ax.set_zlabel("Z Axis")
    ax.set_title(f"Original Mesh: {file_name}", fontsize=12)

    # --- Set Aspect Ratio ---
    # This is key to making the object look correct and not distorted
    original_ranges = np.ptp(vertices, axis=0) # [range_x, range_y, range_z]
    if np.any(original_ranges == 0):
        original_ranges[original_ranges == 0] = 1


    ax.set_box_aspect(original_ranges) # Enforce correct aspect ratio

    # --- Save and Show Plot ---
    try:
        plt.savefig(save_path)
        print(f"Saved plot to: {save_path}")
    except Exception as e:
        print(f"Error saving plot: {e}")
        
    plt.show() # Script will pause here until you close the window
    plt.close(fig)


# =======================================================
# SCRIPT EXECUTION STARTS HERE
# =======================================================

# --- Setup Paths ---
script_dir = os.getcwd() 
data_dir = os.path.join(script_dir, '8samples', '8samples')
search_pattern = os.path.join(data_dir, '*.obj')

# --- Create Output Directory for Plots ---
plots_dir = os.path.join(script_dir, "plots_task1")
os.makedirs(plots_dir, exist_ok=True)

# --- Find Files ---
mesh_files = glob.glob(search_pattern)

if not mesh_files:
    print(f"No .obj files found in: {data_dir}")
else:
    print(f"Found {len(mesh_files)} meshes. Starting Task 1...")
    
    for file_path in mesh_files:
        file_name = os.path.basename(file_path)
        
        print(f"\n=======================================================")
        print(f"Processing: {file_name}")
        print(f"=======================================================")

        # --- 1. Load .obj mesh ---
        try:
            geom = trimesh.load(file_path, force='mesh')
            # --- 2. Extract vertex coordinates (NumPy array) ---
            vertices = geom.vertices
            
            if len(vertices) == 0:
                print("Error: Mesh loaded but has no vertices.")
                continue
                
            # Check for faces (for info only)
            if not (hasattr(geom, 'faces') and len(geom.faces) > 0):
                print(f"Info: '{file_name}' is a Point Cloud (no faces).")

        except Exception as e:
            print(f"Error loading {file_name}: {e}")
            continue 

        # --- 3. Print basic statistics ---
        num_vertices = vertices.shape[0]
        
        # Calculate stats per axis (column-wise)
        v_min = np.min(vertices, axis=0)
        v_max = np.max(vertices, axis=0)
        v_mean = np.mean(vertices, axis=0)
        v_std = np.std(vertices, axis=0)

        print(f"--- Statistics for {file_name} ---")
        print(f"Total Vertices: {num_vertices}")
        print("\n--- Per-Axis Stats ---")
        # f"{'Label':<7}" means "Label, left-aligned in 7 spaces"
        # f"{value:>12.4f}" means "value, right-aligned in 12 spaces, 4 decimal places"
        print(f"{'Axis':<7}: {'X':>12} {'Y':>12} {'Z':>12}")
        print("-" * 46)
        print(f"{'Min':<7}: {v_min[0]:>12.4f} {v_min[1]:>12.4f} {v_min[2]:>12.4f}")
        print(f"{'Max':<7}: {v_max[0]:>12.4f} {v_max[1]:>12.4f} {v_max[2]:>12.4f}")
        print(f"{'Mean':<7}: {v_mean[0]:>12.4f} {v_mean[1]:>12.4f} {v_mean[2]:>12.4f}")
        print(f"{'Std Dev':<7}: {v_std[0]:>12.4f} {v_std[1]:>12.4f} {v_std[2]:>12.4f}")

        # --- 4. Visualize the original mesh (optional) ---
        plot_save_path = os.path.join(plots_dir, f"{os.path.splitext(file_name)[0]}_original.png")
        visualize_original_mesh(vertices, file_name, plot_save_path)

    print("\n=======================================================")
    print("Task 1 processing complete for all files.")
    print("=======================================================")