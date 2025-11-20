import pandas as pd
import numpy as np
import os
from collections import defaultdict

# --- CONFIG ---
csv_file = 'generateTrainData/cleanedData/final_data.csv'
guides_file = 'randomSplitNoOverlap/Test_guides_2.txt'
output_dir = 'mismatch_split'

# Extract identifier from guide file name (e.g., 'Test_guides_1')
guide_id = os.path.splitext(os.path.basename(guides_file))[0]
print(f"guide_id: {guide_id}")
# Ensure output directory exists
os.makedirs(output_dir, exist_ok=True)

# --- STEP 1: Load guide (target) list ---
with open(guides_file, 'r') as f:
    line = f.read()
    target_set = set(g.strip() for g in line.split(',') if g.strip())


# print(f"guides list: {target_set}")
# --- STEP 2: Load CSV file ---
df = pd.read_csv(csv_file)

# Check that necessary columns exist
if 'target' not in df.columns or 'distance' not in df.columns:
    raise ValueError("CSV must contain 'target' and 'distance' columns")

# --- STEP 3: Find matching indices and group by distance ---
distance_groups = defaultdict(list)
for idx, row in df.iterrows():
    # print(f"here is a guide: {target_set[0]}")
    if row['target'].strip() in target_set:
        distance = int(row['distance'])
        distance_groups[distance].append(idx)
    


# --- STEP 4: Save each group to a .npy file ---
for distance_val, indices in distance_groups.items():
    filename = f"{guide_id}_distance_{distance_val}.npy"
    output_path = os.path.join(output_dir, filename)
    np.save(output_path, np.array(indices))
    print(f"Saved {len(indices)} indices to {output_path}")
