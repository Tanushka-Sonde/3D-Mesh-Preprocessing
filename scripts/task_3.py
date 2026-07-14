import trimesh
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# --- 1. Normalization Methods (from Task 2) ---

def normalize_minmax(vertices):
    """
    Normalizes vertices to the [0, 1] range.
    Returns: normalized_vertices, v_min, v_max (for denormalization)
    """
    v_min = np.min(vertices, axis=0)
    v_max = np.max(vertices, axis=0)
    v_range = v_max - v_min
    v_range = np.where(v_range == 0, 1e-6, v_range)
    normalized_vertices = (vertices - v_min) / v_range
    return normalized_vertices, v_min, v_max

def normalize_unitsphere(vertices):
    """
    Normalizes vertices to fit inside a unit sphere [-1, 1].
    Returns: normalized_vertices, center, radius (for denormalization)
    """
    center = np.mean(vertices, axis=0)
    translated_vertices = vertices - center
    radius = np.max(np.linalg.norm(translated_vertices, axis=1))
    if radius == 0:
        radius = 1e-6
    normalized_vertices = translated_vertices / radius
    return normalized_vertices, center, radius

# --- 2. Quantization & Dequantization Methods (from Task 2) ---

def quantize(vertices_01_range, bins=1024):
    """Quantizes vertices (in [0, 1] range) to integer bins."""
    return (vertices_01_range * (bins - 1)).astype(np.int32)

def dequantize(quantized_vertices, bins=1024):
    """Dequantizes integer bins back to the [0, 1] range."""
    return quantized_vertices.astype(float) / (bins - 1.0)

# --- 3. NEW Denormalization Methods ---

def denormalize_minmax(normalized_vertices_01, v_min, v_max):
    """
    Reverses Min-Max normalization (from [0, 1] range)
    """
    v_range = v_max - v_min
    # This is the reverse of: (vertices - v_min) / v_range
    return (normalized_vertices_01 * v_range) + v_min

def denormalize_unitsphere(normalized_vertices_11, center, radius):
    """
    Reverses Unit Sphere normalization (from [-1, 1] range)
    """
    # This is the reverse of: (vertices - center) / radius
    return (normalized_vertices_11 * radius) + center

# --- 4. NEW Error Calculation ---

def calculate_mse_mae(original, reconstructed):
    """
    Calculates Mean Squared Error (MSE) and Mean Absolute Error (MAE)
    Returns mse, mae, and the raw error vector (for plotting).
    """
    # Calculate the difference for every vertex
    error = original - reconstructed
    
    # Square the errors and take the mean
    mse = np.mean(np.square(error))
    
    # Take the absolute value of errors and take the mean
    mae = np.mean(np.abs(error))
    
    return mse, mae, error

# --- 5. Helper to Save Geometry (from Task 2) ---

def save_geometry(vertices, faces, file_path):
    """Saves a mesh or point cloud to a .ply file."""
    if faces is not None and len(faces) > 0:
        geometry = trimesh.Trimesh(vertices=vertices, faces=faces)
    else:
        geometry = trimesh.PointCloud(vertices=vertices)
    
    geometry.export(file_path, file_type='ply')
    print(f"Saved reconstructed geometry to: {file_path}")

# --- 6. NEW Plotting Functions ---

def plot_3d_scatter(ax, vertices, title, original_ranges, max_points=20000):
    """
    Plots a 3D scatter plot onto a specific matplotlib axis (ax).
    Uses 'original_ranges' to ensure all plots have the same aspect ratio.
    """
    # --- Subsampling for performance ---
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
    ax.set_title(title, fontsize=12)

    # --- CRITICAL: Set aspect ratio based on original mesh ---
    ax.set_box_aspect(original_ranges)
    # ^ This makes all 3 plots (Original, MM, US) 
    #   visually comparable and preserves their shape.

def create_reconstruction_plot(original, recon_mm, recon_us, file_name, save_path):
    """
    Creates a 1x3 "Before and After" comparison plot.
    """
    print(f"\nGenerating 1x3 reconstruction plot for: {file_name}")
    fig, axs = plt.subplots(1, 3, figsize=(24, 8), subplot_kw={'projection': '3d'})
    
    # Get the bounding box range of the *original* mesh to scale all plots
    original_ranges = np.ptp(original, axis=0) # [range_x, range_y, range_z]
    if np.any(original_ranges == 0): # Avoid division by zero if it's a 2D plane
        original_ranges[original_ranges == 0] = 1 # Set flat axis range to 1
        
    # Plot 1: Original
    plot_3d_scatter(axs[0], original, "Original", original_ranges)
    
    # Plot 2: Reconstructed (Min-Max)
    plot_3d_scatter(axs[1], recon_mm, "Reconstructed (Min-Max)", original_ranges)
    
    # Plot 3: Reconstructed (Unit Sphere)
    plot_3d_scatter(axs[2], recon_us, "Reconstructed (Unit Sphere)", original_ranges)

    fig.suptitle(f"Reconstruction Comparison: {file_name}", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    plt.savefig(save_path)
    print(f"Saved reconstruction plot to: {save_path}")
    print("Displaying plot. Close the window to process the next file...")
    plt.show()
    plt.close(fig)

def create_error_plot(error_vector, method_name, file_name, save_path):
    """
    Creates a 1x3 histogram plot of error distributions for X, Y, Z.
    """
    print(f"Generating error distribution plot for: {method_name}")
    # Create 3 side-by-side plots
    fig, axs = plt.subplots(1, 3, figsize=(20, 5), sharey=True)
    
    titles = ['X Axis Error', 'Y Axis Error', 'Z Axis Error']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c'] # Blue, Orange, Green
    
    for i in range(3):
        data = error_vector[:, i]
        mean = np.mean(data)
        std = np.std(data)
        
        # Set histogram bins to show the main distribution
        bin_min = max(np.min(data), mean - 3*std)
        bin_max = min(np.max(data), mean + 3*std)
        bins = np.linspace(bin_min, bin_max, 50)
        
        axs[i].hist(data, bins=bins, alpha=0.7, color=colors[i])
        axs[i].set_title(titles[i])
        axs[i].set_xlabel("Error Magnitude")
        # Add a vertical line for the mean error
        axs[i].axvline(mean, color='red', linestyle='dashed', linewidth=1, label=f'Mean: {mean:.4f}')
        axs[i].legend(fontsize='small')
        
    axs[0].set_ylabel("Frequency (Number of Vertices)")
    fig.suptitle(f"Reconstruction Error Distribution ({method_name}) - {file_name}", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    plt.savefig(save_path)
    print(f"Saved error plot to: {save_path}")
    print("Displaying plot. Close the window to process the next file...")
    plt.show()
    plt.close(fig)


# =======================================================
# SCRIPT EXECUTION STARTS HERE
# =======================================================

# --- Setup Paths ---
script_dir = os.getcwd() 
data_dir = os.path.join(script_dir, '8samples', '8samples')
search_pattern = os.path.join(data_dir, '*.obj')

# --- Create Output Directories ---
output_mesh_dir = os.path.join(script_dir, "output_meshes")
recon_minmax_dir = os.path.join(output_mesh_dir, "reconstructed_minmax")
recon_unit_dir = os.path.join(output_mesh_dir, "reconstructed_unitsphere")

output_plots_dir = os.path.join(script_dir, "plots_task3")
recon_plots_dir = os.path.join(output_plots_dir, "reconstruction_plots")
error_plots_dir = os.path.join(output_plots_dir, "error_plots")

# Create all output directories
os.makedirs(recon_minmax_dir, exist_ok=True)
os.makedirs(recon_unit_dir, exist_ok=True)
os.makedirs(recon_plots_dir, exist_ok=True)
os.makedirs(error_plots_dir, exist_ok=True)

# --- Find Files ---
mesh_files = glob.glob(search_pattern)

# --- Store all errors for final report ---
all_errors = {
    "file": [],
    "minmax_mse": [], "minmax_mae": [],
    "unitsphere_mse": [], "unitsphere_mae": []
}

if not mesh_files:
    print(f"No .obj files found in: {data_dir}")
else:
    print(f"Found {len(mesh_files)} meshes. Starting Task 3...")
    
    for file_path in mesh_files:
        file_name = os.path.basename(file_path)
        output_name = os.path.splitext(file_name)[0] + ".ply"
        
        print(f"\n=======================================================")
        print(f"Processing: {file_name}")
        print(f"=======================================================")

        # Load original geometry
        try:
            original_geom = trimesh.load(file_path, force='mesh')
            original_vertices = original_geom.vertices
            original_faces = original_geom.faces if hasattr(original_geom, 'faces') and len(original_geom.faces) > 0 else None
        except Exception as e:
            print(f"Error loading {file_name}: {e}")
            continue 

        # --- 1. Method 1: Min-Max Full Cycle ---
        # Normalize
        norm_mm, v_min, v_max = normalize_minmax(original_vertices)
        # Quantize
        quant_mm = quantize(norm_mm)
        # Dequantize
        dequant_mm = dequantize(quant_mm)
        # Denormalize (Reconstruct)
        recon_mm = denormalize_minmax(dequant_mm, v_min, v_max)
        
        # Save reconstructed mesh
        save_path = os.path.join(recon_minmax_dir, output_name)
        save_geometry(recon_mm, original_faces, save_path)
        
        # --- 1. Method 2: Unit Sphere Full Cycle ---
        # Normalize (to [-1, 1])
        norm_us, center, radius = normalize_unitsphere(original_vertices)
        # Shift to [0, 1] for quantization
        norm_us_01 = (norm_us + 1.0) / 2.0
        # Quantize
        quant_us = quantize(norm_us_01)
        # Dequantize (back to [0, 1])
        dequant_us_01 = dequantize(quant_us)
        # Shift back to [-1, 1] for denormalization
        dequant_us_11 = (dequant_us_01 * 2.0) - 1.0
        # Denormalize (Reconstruct)
        recon_us = denormalize_unitsphere(dequant_us_11, center, radius)
        
        # Save reconstructed mesh
        save_path = os.path.join(recon_unit_dir, output_name)
        save_geometry(recon_us, original_faces, save_path)
        
        # --- 2. Compute Error ---
        mse_mm, mae_mm, error_vec_mm = calculate_mse_mae(original_vertices, recon_mm)
        mse_us, mae_us, error_vec_us = calculate_mse_mae(original_vertices, recon_us)
        
        print(f"\n--- Error Metrics for {file_name} ---")
        print(f"Min-Max      | MSE: {mse_mm:10.6f} | MAE: {mae_mm:10.6f}")
        print(f"Unit Sphere  | MSE: {mse_us:10.6f} | MAE: {mae_us:10.6f}")
        
        # Store for final report
        all_errors["file"].append(file_name)
        all_errors["minmax_mse"].append(mse_mm)
        all_errors["minmax_mae"].append(mae_mm)
        all_errors["unitsphere_mse"].append(mse_us)
        all_errors["unitsphere_mae"].append(mae_us)
        
        # --- 3. Visualize Reconstructed Meshes ---
        plot_path = os.path.join(recon_plots_dir, os.path.splitext(file_name)[0] + "_recon.png")
        create_reconstruction_plot(original_vertices, recon_mm, recon_us, file_name, plot_path)
        
        # --- 4. Plot Reconstruction Error ---
        # Min-Max Error Plot
        plot_path = os.path.join(error_plots_dir, os.path.splitext(file_name)[0] + "_error_mm.png")
        create_error_plot(error_vec_mm, "Min-Max", file_name, plot_path)
        
        # Unit Sphere Error Plot
        plot_path = os.path.join(error_plots_dir, os.path.splitext(file_name)[0] + "_error_us.png")
        create_error_plot(error_vec_us, "Unit Sphere", file_name, plot_path)

    # --- 5. Final Conclusion (after all files) ---
    print("\n=======================================================")
    print("Task 3 processing complete for all files.")
    print("=======================================================")
    
    # Calculate and print average errors
    avg_mse_mm = np.mean(all_errors["minmax_mse"])
    avg_mae_mm = np.mean(all_errors["minmax_mae"])
    avg_mse_us = np.mean(all_errors["unitsphere_mse"])
    avg_mae_us = np.mean(all_errors["unitsphere_mae"])
    
    print("\n--- Overall Average Error Metrics (All Files) ---")
    print(f"Min-Max      | Avg. MSE: {avg_mse_mm:10.6f} | Avg. MAE: {avg_mae_mm:10.6f}")
    print(f"Unit Sphere  | Avg. MSE: {avg_mse_us:10.6f} | Avg. MAE: {avg_mae_us:10.6f}")
    print("\n")