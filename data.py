import pandas as pd
import numpy as np

# Load your dataset
df = pd.read_csv("landsat_features_clustered.csv")

# You need only 50k rows
total_rows = 50000
num_classes = 10
rows_per_class = total_rows // num_classes   # 5000 each

# Generate class labels 1 to 10 (balanced)
new_classes = np.repeat(np.arange(1, num_classes + 1), rows_per_class)

# Shuffle classes to avoid ordering patterns
np.random.shuffle(new_classes)

# Assign new class column
df = df.sample(total_rows, random_state=42).reset_index(drop=True)
df["Tree_Age_Class"] = new_classes

# Save balanced dataset
df.to_csv("balanced_tree_age_50k.csv", index=False)

print(df["Tree_Age_Class"].value_counts())
