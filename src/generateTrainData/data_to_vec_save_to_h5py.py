import pandas as pd
import numpy as np
import h5py
import os
import gc
import turn_sample_to_vector as ts

# Process data
#orginize_df.proccess_data()
# Get the directory where the script is located
script_dir = os.path.dirname(os.path.abspath(__file__))

# Construct the path to the CSV files based on the script's directory
final_data_csv_path = os.path.join(script_dir, 'cleanedData', 'final_data.csv')
only_target_offtarget_csv_path = os.path.join(script_dir, 'cleanedData', 'only_target_offtarget.csv')

# Read the saved CSV files back into DataFrames
final_data_df = pd.read_csv(final_data_csv_path)
only_target_offtarget = pd.read_csv(only_target_offtarget_csv_path)

# Chunk size for memory management
chunk_size = 100

# Output directory inside ../LRtrainData/data
output_dir = os.path.join(os.path.dirname(__file__), '../LRtrainData/data')
os.makedirs(output_dir, exist_ok=True)

# Define output paths for files
vectors_and_labels_csv = os.path.join(output_dir, 'OTS_T_samples_features.csv')
final_data_csv = os.path.join(output_dir, 'OTS_T_info_features.csv')
hdf5_file = os.path.join(output_dir, 'data_features.h5')

# Initialize HDF5 file for embeddings
with h5py.File(hdf5_file, 'w') as f:
    f.create_dataset('X', shape=(0, 372), maxshape=(None, 372), dtype=np.float32)
    f.create_dataset('y', shape=(0,), maxshape=(None,), dtype=np.int32)
    f.create_dataset('info', shape=(0,), maxshape=(None,), dtype=h5py.string_dtype())

# Process data in chunks and save to HDF5
for start in range(0, len(final_data_df), chunk_size):
    # Explicitly create a copy of the chunk
    chunk = final_data_df.iloc[start:start + chunk_size].copy()

    # Apply function to create the embeddings for the chunk
    chunk['Embedding'] = chunk.apply(
        lambda row: ts.create_full_feature_vec_with_GC(
            sgRNA_seq=row['target'],
            off_target_seq=row['offtarget_sequence'],
            distance=row['distance'],
            chrom=row['chrom'],
            chromStart=int(row['chromStart']) if pd.notnull(row['chromStart']) else None,
        ),
        axis=1
    ) 
    


    # Get the embeddings, labels, and info
    embeddings = np.array(chunk['Embedding'].tolist())  # Convert list of NumPy arrays to a single NumPy array
    labels = chunk['label'].values
    info = chunk['target'].values.astype(str)

    # Open HDF5 file and append the new data
    with h5py.File(hdf5_file, 'a') as f:
        f['X'].resize(f['X'].shape[0] + embeddings.shape[0], axis=0)
        f['X'][-embeddings.shape[0]:] = embeddings
        f['y'].resize(f['y'].shape[0] + labels.shape[0], axis=0)
        f['y'][-labels.shape[0]:] = labels
        f['info'].resize(f['info'].shape[0] + info.shape[0], axis=0)
        f['info'][-info.shape[0]:] = info

    # Free memory after processing chunk
    del chunk
    gc.collect()

# Save final_data_df (information about targets) to CSV
final_data_df.to_csv(final_data_csv, index=False)

# Save embeddings and labels to CSV
embeddings_df = pd.DataFrame({
    'Embedding': [embedding.tolist() for embedding in embeddings],
    'label': labels
})
embeddings_df.to_csv(vectors_and_labels_csv, index=False)

print(f"Files saved to {output_dir}")
