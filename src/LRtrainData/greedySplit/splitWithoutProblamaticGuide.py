import numpy as np
import pandas as pd
import os
from k_groups_utilities import create_k_balanced_groups

# Define paths
dataset_path = "data/OTS_T_info.csv"  # Path to dataset
guides_folder = "split_guides_filtered"  # Folder to store guide files
output_folder = "split_data_filtered"  # New folder for output
target_column = "target"  # Column containing guide sequences
label_column = "label"  # Column containing labels (0/1)

# Problematic guide to exclude
excluded_guide = "GGTGGTGTGGGCCCAGGAGGNGG"

# Output names for k-balanced splitting
output_name = "split_data_filtered"
separate_grna_path = "split_guides_filtered"
k = 2  # Split the remaining 109 guides into 2 balanced groups

# Read the dataset
dataset = pd.read_csv(dataset_path, encoding='ISO-8859-1')

# Filter out the problematic guide before splitting
filtered_dataset = dataset[dataset[target_column] != excluded_guide]
filtered_dataset.to_csv("data/OTS_T_info_filtered.csv", index=False)  # Save filtered dataset

# Split the remaining 109 guides into 2 groups
create_k_balanced_groups("data/OTS_T_info_filtered.csv", target_column, label_column, k, output_name, separate_grna_path)

print(f"Dataset successfully split into {k} balanced groups (excluding {excluded_guide})!")

# The list of guide text files (now from split_guides_filtered)
guide_files = [
    "Test_guides_1.txt", 
    "Test_guides_2.txt", 
    "Train_guides_1.txt", 
    "Train_guides_2.txt"
]

# Ensure the output folder exists
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Function to load guides from a text file
def load_guides(file_path):
    with open(file_path, 'r') as file:
        guides = file.read().strip().split(", ")
    return guides

# Function to get indices of rows in the dataset matching the guides
def get_matching_indices(guides):
    indices = filtered_dataset[filtered_dataset[target_column].isin(guides)].index.tolist()
    return sorted(indices)

# Process each guide file and save the corresponding .npy file
for guide_file in guide_files:
    guide_path = os.path.join(guides_folder, guide_file)
    guides = load_guides(guide_path)  # Load guides from file
    
    # Get the matching indices from the filtered dataset
    matching_indices = get_matching_indices(guides)
    
    # Output .npy file path
    output_file = os.path.join(output_folder, f"{guide_file.replace('.txt', '_indices.npy')}")
    
    # Save the matching indices as .npy
    np.save(output_file, np.array(matching_indices))
    print(f"Saved {output_file} with {len(matching_indices)} indices.")
