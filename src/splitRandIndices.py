import numpy as np
import h5py

hdf5_file = "LRtrainData/data/data.h5"

def splitStratified(size): 
    # Open the file and load the labels
    with h5py.File(hdf5_file, 'r') as f:
        labels = f['y'][:]
    # for same results i each run
    np.random.seed(42)    
    # Create indices for class 1 and class 0
    class_1_indices = np.where(labels == 1)[0]
    class_0_indices = np.where(labels == 0)[0]
    
    # Shuffle the indices randomly
    np.random.shuffle(class_1_indices)
    np.random.shuffle(class_0_indices)
    
    # Check class sizes and ensure no out-of-bounds issues
    mid_class_1 = min(len(class_1_indices) // 2, size // 2)
    mid_class_0 = min(len(class_0_indices) // 2, size // 2)
    
    # Split class 1 indices evenly
    class_1_first = class_1_indices[:mid_class_1]
    class_1_second = class_1_indices[mid_class_1:]
    
    # Split class 0 indices evenly
    class_0_first = class_0_indices[:mid_class_0]
    class_0_second = class_0_indices[mid_class_0:]
    
    # Combine the splits for each class
    first_indices = np.concatenate([class_1_first, class_0_first])
    second_indices = np.concatenate([class_1_second, class_0_second])
    
    # Shuffle the final indices
    first_indices = np.sort(first_indices)
    second_indices = np.sort(second_indices)
    
    # Ensure indices are within bounds
    first_indices = first_indices[first_indices < size]
    second_indices = second_indices[second_indices < size]
    
    # Save the indices to files
    np.save('first_indices.npy', first_indices)
    np.save('second_indices.npy', second_indices)
    
    print("first indices:", first_indices[:5], "Size:", len(first_indices))
    print("second indices:", second_indices[:5], "Size:", len(second_indices))
    


# Open the file and check the size of the features or labels
with h5py.File(hdf5_file, 'r') as f:
    features = f['X']  # Assuming 'X' is your feature dataset
    
    # Get the number of samples (size of the dataset)
    total_size = len(features)  # or len(labels), they should be the same length
    print(f"Total size of the dataset: {total_size}")
    
splitStratified(total_size)
