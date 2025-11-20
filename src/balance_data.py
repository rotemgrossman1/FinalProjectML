import numpy as np
import h5py

# === CONFIGURATION ===
hdf5_file = "LRtrainData/data/data.h5"               # HDF5 file with labels
first_indices_file = "first_indices.npy"
second_indices_file = "second_indices.npy"
ratio = 1/1                               # Desired ratio: positive : negative (e.g., 1/3 for 1:3)

# === Load labels from HDF5 ===
with h5py.File(hdf5_file, 'r') as f:
    labels = f['y'][:]  # shape: (num_samples,)

# === Load original stratified splits ===
first_indices = np.load(first_indices_file)
second_indices = np.load(second_indices_file)

def balance_indices(indices, ratio):
    """Return balanced subset of indices according to a given positive:negative ratio."""
    pos_indices = [i for i in indices if labels[i] == 1]
    neg_indices = [i for i in indices if labels[i] == 0]

    num_pos = len(pos_indices)
    max_neg = int(num_pos / ratio)

    # Downsample negatives if needed
    if len(neg_indices) > max_neg:
        np.random.shuffle(neg_indices)
        neg_indices = neg_indices[:max_neg]

    balanced = np.array(pos_indices + neg_indices)
    np.random.shuffle(balanced)
    return np.sort(balanced)

# === Balance the splits ===
first_balanced = balance_indices(first_indices, ratio)
second_balanced = balance_indices(second_indices, ratio)

# === Save the new balanced index files ===
np.save("first_balanced.npy", first_balanced)
np.save("second_balanced.npy", second_balanced)

# === Print summary ===
def print_summary(name, indices):
    pos = np.sum(labels[indices] == 1)
    neg = np.sum(labels[indices] == 0)
    print(f"{name} - Total: {len(indices)} | Pos: {pos}, Neg: {neg} (Ratio ≈ {pos}:{neg})")

print_summary("First Balanced", first_balanced)
print_summary("Second Balanced", second_balanced)
