# 3D Mesh Preprocessing Assignment

This project demonstrates the process of loading, normalizing, quantizing, and analyzing 3D mesh data. All code is written in Python.

extract the meshes from https://drive.google.com/file/d/1HNsrM8jr74A7eMhSeuCAYg0P0j7k6QZ5/view and move it into our folder

##  File Structure

  * `/8samples/8samples/`: Contains the original `.obj` mesh files.
  * `/scripts/`: Contains all Python scripts (`task1.py`, `task2.py`, `task3.py`).
  * `/scripts/plots_task1/`: **[Generated]** Contains visualizations of the original meshes.
  * `/scripts/plots_task2/`: **[Generated]** Contains 2x2 comparison plots of normalized/quantized meshes.
  * `/scripts/plots_task3/`: **[Generated]** Contains 1x3 reconstruction and error distribution plots.
  * `/scripts/output_meshes/`: **[Generated]** Contains all processed `.ply` files:
      * `minmax_normalized/`: Meshes normalized to a [0, 1] cube.
      * `minmax_quantized/`: Meshes quantized to [0, 1023] integers.
      * `unitsphere_normalized/`: Meshes normalized to a [-1, 1] sphere.
      * `unitsphere_quantized/`: Meshes quantized to [0, 1023] integers.
      * `reconstructed_minmax/`: Final meshes after de-quantizing/de-normalizing Min-Max.
      * `reconstructed_unitsphere/`: Final meshes after de-quantizing/de-normalizing Unit Sphere.

##  How to Run

### 1\. Installation

This project requires the following Python libraries:

  * `trimesh`
  * `numpy`
  * `matplotlib`

You can install them using pip:

```sh
pip install trimesh numpy matplotlib
```

### 2\. Execution

All scripts are designed to be run from the main **`tanushka_mixar`** directory.

```sh
# Navigate to the root mixar folder
cd C:\Data\vs codes\mixar

# Run each task sequentially
python scripts/task1.py
python scripts/task2.py
python scripts/task3.py
```

**Note:** Each script will open plot windows. You must close each plot window for the script to continue processing the next file.

## Key Observations

The primary finding of this analysis is the critical trade-off between **numerical error** and **structural preservation**.

  * **Structure is Distorted by Min-Max:** The Task 2 visualizations (the 2x2 grids) clearly show that **Min-Max normalization severely distorts the object's shape**. It scales each axis (X, Y, Z) independently to fit a `[0,1]` cube, which destroys the object's original aspect ratio. A tall mesh like `person.obj` becomes short and wide.

  * **Structure is Preserved by Unit Sphere:** **Unit Sphere normalization perfectly preserves the object's aspect ratio**. By scaling all axes by a single uniform `radius`, the object's shape remains identical to the original, just smaller and centered.

  * **The "Error" Paradox:** Task 3's error analysis (MSE/MAE) reveals a counter-intuitive result: **Min-Max normalization produces a *lower* numerical error** (a smaller MSE/MAE) than the Unit Sphere method.

  * **Why Min-Max Has Lower Error:** The error distribution plots (histograms) from Task 3 show why. The error from Min-Max is **anisotropic** (uneven). For a flat object like `table.obj`, the Z-axis range is tiny, so the Z-error is almost zero, which dramatically pulls down the *average* MSE. This masks the larger errors on the X and Y axes.

  * **Why Unit Sphere's Error is "Better":** The error from Unit Sphere is **isotropic** (even). The error is distributed uniformly across all three axes because it's scaled by one common radius. This results in a slightly higher *average* MSE, but the error is consistent and doesn't favor one axis over another.

  * **Conclusion:** For AI tasks, preserving the 3D structure and aspect ratio of an object is almost always the top priority. An AI model needs to learn what a "person" *looks* like. Therefore, **Unit Sphere is the superior method for this use case**, as the visual distortion from Min-Max would be detrimental. The slightly lower numerical MSE from Min-Max is misleading and comes at the cost of the most important feature: the object's shape.