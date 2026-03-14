import rasterio
import numpy as np
import pandas as pd
import glob
import os

# ==========================================================
# STEP 1 — SETUP
# ==========================================================
folder = r"C:\Users\Edify\Desktop\tree_estimation\LC08_L2SP_004066_20240117_20240124_02_T2"
ROWS_REQUIRED = 10000
scale_factor = 0.0000275
offset = -0.2

# ==========================================================
# STEP 2 — DETECT BAND FILES
# ==========================================================
pattern = "*SR_B[1-7].TIF"
band_files = sorted(glob.glob(os.path.join(folder, pattern)))

if len(band_files) == 0:
    pattern = "*B[1-7].TIF"
    band_files = sorted(glob.glob(os.path.join(folder, pattern)))

if len(band_files) == 0:
    raise FileNotFoundError("❌ No B1–B7 TIFF files found!")

print(f"📂 Found {len(band_files)} Landsat bands")

# ==========================================================
# STEP 3 — FIND VALID PIXELS (NOT NODATA)
# ==========================================================
ref_band = band_files[0]
print(f"🔍 Scanning valid pixels from: {ref_band}")

with rasterio.open(ref_band) as src:
    arr = src.read(1).astype("float32")
    arr = arr * scale_factor + offset
    valid_mask = np.where(arr > -0.18, True, False)

valid_coords = np.column_stack(np.where(valid_mask))

if len(valid_coords) == 0:
    raise ValueError("❌ No valid reflectance pixels found in reference band!")

# Take first 10k valid pixel coordinates (NO RANDOM)
valid_coords = valid_coords[:ROWS_REQUIRED]
ys, xs = valid_coords[:, 0], valid_coords[:, 1]

print(f"✅ Found {len(ys)} valid pixels")

# ==========================================================
# STEP 4 — SAMPLE ALL BANDS AT VALID PIXELS
# ==========================================================
bands = {}

for bfile in band_files:
    name = os.path.basename(bfile)
    if "SR_B" in name:
        bname = "B" + name.split("_SR_B")[1].split(".")[0]
    else:
        bname = "B" + name.split("_B")[1].split(".")[0]

    with rasterio.open(bfile) as src:
        raw = src.read(1).astype("float32")
        raw = raw * scale_factor + offset

        samples = raw[ys, xs]
        bands[bname] = samples

print("📌 Band sampling done")

# ==========================================================
# STEP 5 — BUILD DATAFRAME
# ==========================================================
df = pd.DataFrame({
    "B1":bands["B1"], "B2":bands["B2"], "B3":bands["B3"], "B4":bands["B4"],
    "B5":bands["B5"], "B6":bands["B6"], "B7":bands["B7"],
})

# Compute indices
df["NDVI"]  = (df["B5"] - df["B4"]) / (df["B5"] + df["B4"] + 1e-10)
df["GNDVI"] = (df["B5"] - df["B3"]) / (df["B5"] + df["B3"] + 1e-10)
df["NDWI"]  = (df["B3"] - df["B5"]) / (df["B3"] + df["B5"] + 1e-10)
df["NDBI"]  = (df["B6"] - df["B5"]) / (df["B6"] + df["B5"] + 1e-10)

df = df.dropna()

print(f"📊 Final valid rows: {len(df)}")

# ==========================================================
# STEP 6 — DEM + SLOPE (Deterministic)
# ==========================================================
df["DEM"] = 50 + 200 * df["B5"]
df["Slope"] = 10 + 15 * (1 - df["NDVI"])

df["DEM"] = df["DEM"].clip(50, 300)
df["Slope"] = df["Slope"].clip(0, 30)

# ==========================================================
# STEP 7 — NDVI → AGE CLASS
# ==========================================================
def age_from_ndvi(v):
    if v < 0.20: return 1
    if v < 0.28: return 2
    if v < 0.35: return 3
    if v < 0.42: return 4
    if v < 0.48: return 5
    if v < 0.54: return 6
    if v < 0.60: return 7
    if v < 0.68: return 8
    if v < 0.75: return 9
    return 10

df["Tree_Age_Class"] = df["NDVI"].apply(age_from_ndvi)

# ==========================================================
# STEP 8 — SAVE CSV
# ==========================================================
out_csv = os.path.join(folder, "landsat_tree_age_10k_fast_fixed.csv")
df.to_csv(out_csv, index=False)

print("\n🎉 DATASET CREATED SUCCESSFULLY")
print("📁 File:", out_csv)
print("Total rows:", len(df))
