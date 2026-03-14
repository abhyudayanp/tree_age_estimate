import rasterio
import numpy as np
import pandas as pd
import glob
import os

# Path to your Landsat folder
folder = r"C:\Users\Edify\Desktop\tree_estimation\LC08_L2SP_004066_20240117_20240124_02_T2"

# Find all TIF files in the folder
tif_files = sorted(glob.glob(os.path.join(folder, "*.TIF")))

if not tif_files:
    print("❌ No TIF files found in the folder. Check the path.")
else:
    print(f"✅ Found {len(tif_files)} TIF files in folder:\n")
    for f in tif_files:
        print("   ", os.path.basename(f))

# Dictionary to store statistics
band_stats = []

for tif in tif_files:
    band_name = os.path.basename(tif).split("_")[-1].split(".")[0]  # e.g., SR_B4
    try:
        with rasterio.open(tif) as src:
            band = src.read(1).astype("float32")
            band[band <= 0] = np.nan  # remove invalids
            mean_val = np.nanmean(band)
            std_val = np.nanstd(band)
            min_val = np.nanmin(band)
            max_val = np.nanmax(band)
            count = np.sum(~np.isnan(band))
            
            band_stats.append({
                "File": os.path.basename(tif),
                "Band": band_name,
                "Width": src.width,
                "Height": src.height,
                "Valid_Pixels": int(count),
                "Mean": round(mean_val, 2),
                "StdDev": round(std_val, 2),
                "Min": round(min_val, 2),
                "Max": round(max_val, 2),
                "CRS": src.crs,
                "Resolution": src.res
            })
    except Exception as e:
        print(f"⚠️ Error reading {tif}: {e}")

# Create DataFrame summary
if band_stats:
    df_stats = pd.DataFrame(band_stats)
    print("\n📊 Landsat Dataset Summary:")
    print(df_stats)

    # Save report to CSV
    summary_path = os.path.join(folder, "landsat_band_summary.csv")
    df_stats.to_csv(summary_path, index=False)
    print(f"\n✅ Summary saved to: {summary_path}")
else:
    print("⚠️ No valid bands were read.")
