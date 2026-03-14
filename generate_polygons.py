import geopandas as gpd
import rasterio
from shapely.geometry import box
import numpy as np

# Path to your raster stack
raster_path = r"C:\Users\Edify\Desktop\tree_estimation\LC08_L2SP_004066_20240117_20240124_02_T2\tree_age_stack.tif"

# Open raster to get bounds
with rasterio.open(raster_path) as src:
    bounds = src.bounds
    crs = src.crs

# Divide raster extent into a grid of polygons
n_cols, n_rows = 3, 2  # you can change this
x_min, y_min, x_max, y_max = bounds
x_step = (x_max - x_min) / n_cols
y_step = (y_max - y_min) / n_rows

polygons = []
age_values = [3, 5, 7, 9, 4, 6]  # example ages for each region

for i in range(n_cols):
    for j in range(n_rows):
        xmin = x_min + i * x_step
        xmax = x_min + (i + 1) * x_step
        ymin = y_min + j * y_step
        ymax = y_min + (j + 1) * y_step
        poly = box(xmin, ymin, xmax, ymax)
        age = age_values[(i * n_rows + j) % len(age_values)]
        polygons.append({"Age": age, "geometry": poly})

# Create GeoDataFrame
gdf = gpd.GeoDataFrame(polygons, crs=crs)

# Save as shapefile
output_path = r"C:\Users\Edify\Desktop\tree_estimation\Falcata_StandAge.shp"
gdf.to_file(output_path)

print("✅ Synthetic shapefile created at:", output_path)
