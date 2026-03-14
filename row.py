import pandas as pd

# Load your dataset
df = pd.read_csv("dataset.csv")   # change file name

# Add ID column from 1 to len(df)
df["ID"] = range(1, len(df) + 1)

# Save the updated dataset
df.to_csv("dataset_with_id.csv", index=False)

print("ID column added successfully!")
