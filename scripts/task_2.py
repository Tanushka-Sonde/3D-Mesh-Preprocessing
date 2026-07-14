import trimesh
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
# This import is necessary for 3D plotting
from mpl_toolkits.mplot3d import Axes3D

# --- 1. Normalization Methods ---
# (Unchanged)
def normalize_minmax(vertices):
    v_min = np.min(vertices, axis=0)
    v_max = np.max(vertices, axis=0)
    v_range = v_max - v_min
    v_range = np.where(v_range == 0, 1e-6, v_range)
    normalized_vertices = (vertices - v_min) / v_range
    return normalized_vertices, v_min, v_max

def normalize_unitsphere(vertices):
    center = np.mean(vertices, axis=0)
    translated_vertices = vertices - center
    radius = np.max(np.linalg.norm(translated_vertices, axis=1))
    if radius == 0:
        radius = 1e-6
    normalized_vertices = translated_vertices / radius
    return normalized_vertices, center, radius

# --- 2. Quantization & Dequantization Methods ---
# (Unchanged)
def quantize(vertices_01_range, bins=1024):
    return (vertices_01_range * (bins - 1)).astype(np.int32)

def dequantize(quantized_vertices, bins=1024):
    return quantized_vertices.astype(float) / (bins - 1.0)

# --- 3. Helper to Save Mesh ---
# (Unchanged)
def save_geometry(vertices, faces, file_path):
    if faces is not None and len(faces) > 0:
        geometry = trimesh.Trimesh(vertices=vertices, faces=faces)
    else:
        geometry = trimesh.PointCloud(vertices=vertices)
    geometry.export(file_path, file_type='ply')
    print(f"Saved geometry to: {file_path}")


# --- 4. NEW Helper to plot one 3D scatter on a given axis ---

def plot_3d_scatter(ax, vertices, title, norm_type, max_points=20000):
    """
    Plots a 3D scatter plot onto a *specific matplotlib axis* (ax).
    Subsamples for performance.
    """
    
    # --- Subsampling ---
    if len(vertices) > max_points:
        indices = np.random.choice(len(vertices), max_points, replace=False)
        plot_vertices = vertices[indices]
    else:
        plot_vertices = vertices
    
    # --- Plotting ---
    x = plot_vertices[:, 0]
    y = plot_vertices[:, 1]
    z = plot_vertices[:, 2]
    
    ax.scatter(x, y, z, s=0.5, c=z, cmap='viridis')

    # --- Set Labels and Title ---
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(title, fontsize=10)

    # --- Set Aspect Ratio ---
    if norm_type == "minmax":
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.set_zlim([0, 1])
    elif norm_type == "unitsphere":
        ax.set_xlim([-1, 1])
        ax.set_ylim([-1, 1])
        ax.set_zlim([-1, 1])
        
    ax.set_box_aspect([1,1,1]) # Enforce equal aspect ratio


# --- 5. NEW Function to create the 2x2 Comparison Grid ---

def create_comparison_plot(file_name, vertices_dict, save_dir):
    """
    Creates a 2x2 grid plot for comparison and saves it to a file.
    """
    
    print(f"\nGenerating 2x2 comparison plot for: {file_name}")
    
    # Create a 2x2 grid of 3D subplots
    fig, axs = plt.subplots(2, 2, figsize=(15, 15), 
                            subplot_kw={'projection': '3d'})

    # --- Plot all 4 versions ---
    
    # Top-Left: Normalized (Min-Max)
    plot_3d_scatter(axs[0, 0], vertices_dict["norm_minmax"], 
                    'Normalized (Min-Max)', 'minmax')

    # Top-Right: Quantized Effect (Min-Max)
    plot_3d_scatter(axs[0, 1], vertices_dict["quant_minmax"], 
                    'Quantized Effect (Min-Max)', 'minmax')

    # Bottom-Left: Normalized (Unit Sphere)
    plot_3d_scatter(axs[1, 0], vertices_dict["norm_unit"], 
                    'Normalized (Unit Sphere)', 'unitsphere')

    # Bottom-Right: Quantized Effect (Unit Sphere)
    plot_3d_scatter(axs[1, 1], vertices_dict["quant_unit"], 
                    'Quantized Effect (Unit Sphere)', 'unitsphere')

    # --- Finalize and Save Plot ---
    
    # Add a main title
    fig.suptitle(f"Normalization & Quantization Comparison\n{file_name}", fontsize=16)
    # Adjust layout to prevent title overlap
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # --- Save the Plot ---
    plot_filename = os.path.splitext(file_name)[0] + "_comparison.png"
    save_path = os.path.join(save_dir, plot_filename)
    
    try:
        plt.savefig(save_path)
        print(f"Saved comparison plot to: {save_path}")
    except Exception as e:
        print(f"Error saving plot: {e}")

    # --- Show the Plot ---
    # The script will pause here until you close the plot window.
    print("Displaying plot. Close the window to process the next file...")
    plt.show()
    
    # Close the figure to free up memory
    plt.close(fig)


# =======================================================
# SCRIPT EXECUTION STARTS HERE
# =======================================================

# --- Setup Paths ---
script_dir = os.getcwd() 
data_dir = os.path.join(script_dir, '8samples', '8samples')
search_pattern = os.path.join(data_dir, '*.obj')

# --- Create Output Directories ---
output_dir = os.path.join(script_dir, "output_meshes")
plots_dir = os.path.join(script_dir, "plots_task2") # <-- NEW FOLDER FOR PLOTS

# Directories for Meshes
norm_minmax_dir = os.path.join(output_dir, "minmax_normalized")
quant_minmax_dir = os.path.join(output_dir, "minmax_quantized")
norm_unit_dir = os.path.join(output_dir, "unitsphere_normalized")
quant_unit_dir = os.path.join(output_dir, "unitsphere_quantized")

# Create all directories
os.makedirs(norm_minmax_dir, exist_ok=True)
os.makedirs(quant_minmax_dir, exist_ok=True)
os.makedirs(norm_unit_dir, exist_ok=True)
os.makedirs(quant_unit_dir, exist_ok=True)
os.makedirs(plots_dir, exist_ok=True) # <-- CREATE PLOTS FOLDER

# --- Find Files ---
mesh_files = glob.glob(search_pattern)

if not mesh_files:
    print(f"No .obj files found in: {data_dir}")
else:
    # Process ALL found files
    files_to_process = mesh_files
    print(f"Found {len(mesh_files)} meshes. Processing all {len(files_to_process)} file(s).")
    
    for file_path in files_to_process:
        file_name = os.path.basename(file_path)
        output_name = os.path.splitext(file_name)[0] + ".ply"
        
        print(f"\n=======================================================")
        print(f"Processing: {file_name}")
        print(f"=======================================================")

        # Load original geometry
        try:
            original_geom = trimesh.load(file_path, force='mesh')
            original_vertices = original_geom.vertices
            if hasattr(original_geom, 'faces') and len(original_geom.faces) > 0:
                original_faces = original_geom.faces
            else:
                original_faces = None 
                print(f"Info: '{file_name}' loaded as a Point Cloud (no faces).")
        except Exception as e:
            print(f"Error loading {file_name}: {e}")
            continue 

        # --- Method 1: Min-Max ---
        print("--- Applying Min-Max ---")
        norm_minmax_verts, v_min, v_max = normalize_minmax(original_vertices)
        save_path = os.path.join(norm_minmax_dir, output_name)
        save_geometry(norm_minmax_verts, original_faces, save_path)
        
        quant_minmax_verts = quantize(norm_minmax_verts)
        save_path = os.path.join(quant_minmax_dir, output_name)
        save_geometry(quant_minmax_verts, original_faces, save_path)
        
        vis_quant_minmax_verts = dequantize(quant_minmax_verts)
        
        # --- Method 2: Unit Sphere ---
        print("\n--- Applying Unit Sphere ---")
        norm_unit_verts, center, radius = normalize_unitsphere(original_vertices)
        save_path = os.path.join(norm_unit_dir, output_name)
        save_geometry(norm_unit_verts, original_faces, save_path)
        
        norm_unit_shifted = (norm_unit_verts + 1.0) / 2.0
        quant_unit_verts = quantize(norm_unit_shifted)
        save_path = os.path.join(quant_unit_dir, output_name)
        save_geometry(quant_unit_verts, original_faces, save_path)
        
        vis_quant_unit_verts_01 = dequantize(quant_unit_verts)
        vis_quant_unit_verts = (vis_quant_unit_verts_01 * 2.0) - 1.0
        
        # --- 4. Visualization (CALLING THE NEW GRID FUNCTION) ---
        
        # Store all vertices in a dictionary to pass to the plot function
        plot_data = {
            "norm_minmax": norm_minmax_verts,
            "quant_minmax": vis_quant_minmax_verts,
            "norm_unit": norm_unit_verts,
            "quant_unit": vis_quant_unit_verts
        }
        
        create_comparison_plot(file_name, plot_data, plots_dir)

    print("\n=======================================================")
    print("Task 2 processing complete for all files.")
    print("=======================================================")