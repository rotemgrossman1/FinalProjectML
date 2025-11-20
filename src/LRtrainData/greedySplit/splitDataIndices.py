import numpy as np
import pandas as pd
import os
from k_groups_utilities import create_k_balanced_groups


# Define paths
dataset_path = r"C:\Users\rotemgrossman\Desktop\thired_year\lab_project\final_proj\src\LRtrainData\data\OTS_T_info.csv"  # Adjust this to the actual path of your CSV file
guides_folder = "split_guides"  # Folder where the guide files are stored
output_folder = "split_data"  # Folder to save the output .npy files
target_column = "target"  # Column containing the target values
label_column = "label"  # Column containing the label values
# Output paths and variables for creating k-balanced groups
output_name = "split_data"
separate_grna_path = "split_guides"  # Folder to save separate groups
k = 2  # Set the number of groups

# # Create k-balanced groups using the create_k_balanced_groups method
# create_k_balanced_groups(dataset_path, target_column, label_column, k, output_name, separate_grna_path)

# print(f"Dataset successfully split into {k} balanced groups!")


# The list of guide text files
guide_files = [
    "Test_guides_1.txt", 
    "Test_guides_2.txt", 
]

# Ensure the output folder exists
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Read the dataset
dataset = pd.read_csv(dataset_path, encoding='ISO-8859-1')

# Function to load guides from a text file
def load_guides(file_path):
    with open(file_path, 'r') as file:
        guides = file.read().strip().split(", ")
    return guides

# Function to get indices of rows in the dataset matching the guides
def get_matching_indices(guides):
    indices = dataset[dataset['target'].isin(guides)].index.tolist()
    return sorted(indices)  # Sort the indices before returning

# Process each guide file and save the corresponding .npy file
for guide_file in guide_files:
    guide_path = os.path.join(guides_folder, guide_file)
    guides = load_guides(guide_path)  # Load the guides from the file
    
    # Get the matching indices from the dataset for these guides
    matching_indices = get_matching_indices(guides)
    
    # Output .npy file path
    output_file = os.path.join(output_folder, f"{guide_file.replace('.txt', '_indices.npy')}")
    
    # Save the matching indices as .npy
    np.save(output_file, np.array(matching_indices))
    print(f"Saved {output_file} with {len(matching_indices)} indices.")
