import os
import pandas as pd

# ======= CONFIGURE YOUR FOLDER PATH =======
base_path = "/Users/abhyudayanpadur/Desktop/tree_age_estimate/LC08_L2SP_004066_20240117_20240124_02_T2"

# ======= SCAN FILES =======
print(f"📂 Scanning folder: {base_path}\n")

file_summary = []
for root, dirs, files in os.walk(base_path):
    for file in files:
        full_path = os.path.join(root, file)
        ext = os.path.splitext(file)[1].lower()
        size_mb = os.path.getsize(full_path) / (1024 * 1024)
        file_summary.append([root, file, ext, round(size_mb, 2)])

df = pd.DataFrame(file_summary, columns=["Folder", "Filename", "Extension", "Size_MB"])

# ======= PRINT SUMMARY =======
print("📊 File type summary:\n")
print(df["Extension"].value_counts(), "\n")

# ======= LIST IMPORTANT FILES =======
print("🌍 Shapefiles found:")
print(df[df["Extension"] == ".shp"][["Folder", "Filename"]], "\n")

print("🛰️ TIF files found:")
print(df[df["Extension"] == ".tif"][["Folder", "Filename"]].head(20), "\n")

print("📘 CSV files found:")
print(df[df["Extension"] == ".csv"][["Folder", "Filename"]], "\n")

# ======= OPTIONAL: PREVIEW FIRST CSV =======
csv_files = df[df["Extension"] == ".csv"]["Folder"].tolist()
if csv_files:
    csv_path = os.path.join(csv_files[0], df[df["Extension"] == ".csv"]["Filename"].iloc[0])
    try:
        data = pd.read_csv(csv_path)
        print(f"🔍 Preview of first CSV: {csv_path}")
        print(data.head(), "\n")
    except Exception as e:
        print(f"⚠️ Could not read CSV: {e}")

print("✅ Folder analysis complete.")
