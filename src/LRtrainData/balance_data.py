import numpy as np
import pandas as pd
import random

def load_indices(file_path):
    """Load indices from a .npy file."""
    indices = np.load(file_path)
    return indices

def load_sample_labels(csv_file):
    """Load sample labels from a CSV file."""
    df = pd.read_csv(csv_file, encoding='ISO-8859-1')
    labels = df['label'].astype(int).values  # Convert labels to integers
    return labels

def balance_negative_samples(all_indices, sample_labels, ratio=1):
    """
    Balance the dataset by randomly removing negative samples to achieve the desired positive:negative ratio.
    
    :param all_indices: Indices of all samples (both 0 and 1)
    :param sample_labels: The labels (0 or 1) corresponding to the indices
    :param ratio: Desired ratio of positive to negative samples (default is 1:1)
    :return: Balanced indices for both classes, sorted in ascending order
    """
    
    # Ensure indices are within the valid range
    max_index = len(sample_labels) - 1
    all_indices = [i for i in all_indices if i <= max_index]  # Remove out-of-bound indices
    
    positive_indices = [i for i in all_indices if sample_labels[i] == 1]
    negative_indices = [i for i in all_indices if sample_labels[i] == 0]
    
    num_positive = len(positive_indices)
    num_negative = int(num_positive * ratio)  # Number of negative samples needed
    
    # Ensure there are enough negative samples to sample from
    if num_negative > len(negative_indices):
        sampled_negative_indices = negative_indices  # Use all available negative samples
    else:
        sampled_negative_indices = random.sample(negative_indices, num_negative)
    
    balanced_indices = np.concatenate([positive_indices, sampled_negative_indices])
    balanced_indices = np.sort(balanced_indices)
    
    return balanced_indices

def save_balanced_indices(indices, output_file):
    """Save the balanced indices to a numpy file."""
    np.save(output_file, indices)

def main():
    # Define paths to the .npy files (for training datasets) and the sample labels CSV
    indices_files = [
        'split_data_filtered/Train_guides_1_indices.npy',
        'split_data_filtered/Train_guides_2_indices.npy',
        'split_data_filtered/Test_guides_2_indices.npy',
        'split_data_filtered/Test_guides_1_indices.npy'
    ]
    samples_csv_file = 'data/OTS_T_info.csv'  # CSV file containing sample labels

    # Load sample labels from the CSV
    sample_labels = load_sample_labels(samples_csv_file)

    # Set the desired balance ratio (e.g., 1:1, 1:2, 1:3)
    balance_ratio = 1  # Change this value depending on your needs (1:1, 1:2, 1:3, etc.)

    for indices_file in indices_files:
        # Load the indices for the current dataset
        indices = load_indices(indices_file)
        
        # Balance the dataset (positive and negative samples)
        balanced_indices = balance_negative_samples(indices, sample_labels, ratio=balance_ratio)
        
        # Save the balanced indices to a new .npy file
        output_file = indices_file.replace('.npy', '_balanced.npy')
        save_balanced_indices(balanced_indices, output_file)

if __name__ == "__main__":
    main()
