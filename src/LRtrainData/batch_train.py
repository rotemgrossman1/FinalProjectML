import h5py
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import accuracy_score, precision_score, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import SGDClassifier
import numpy as np
import time

# Custom Dataset class for HDF5 (to be able to open h5py file with dataloader)
class HDF5Dataset(Dataset):
    def __init__(self, filepath, indices, lock=None):
        self.filepath = filepath
        self.indices = indices
        self.lock = lock
        # Open file safely
        if self.lock is None:
            self.file = h5py.File(filepath, 'r')
        else:
            with self.lock:
                self.file = h5py.File(filepath, 'r')

        self.features = self.file['X']
        self.labels = self.file['y']

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        index = self.indices[idx]
        if self.lock is None:
            X = self.features[index]
            y = self.labels[index]
        else:
            with self.lock:
                X = self.features[index]
                y = self.labels[index]
        return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)

    def __del__(self):
        if hasattr(self, 'file') and self.file:
            self.file.close()

def create_weighted_dataloader(dataset, batch_size):
    """Creates a DataLoader with weighted sampling to handle class imbalance.

    Args:
        dataset (Dataset): The dataset to load.
        batch_size (int): The batch size for training.

    Returns:
        DataLoader: A PyTorch DataLoader with weighted sampling.
    """
    # Ensure labels are correctly extracted from the subset
    labels = dataset.labels[:]  # or dataset.labels[dataset.indices] if it's a subset

    # Calculate class counts and weights
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels]

    # Adjust sample_weights to reflect the subset indices
    # Make sure that the sample weights only correspond to valid indices in the subset
    sample_weights = sample_weights[dataset.indices]  # Only use indices in the subset

    # Create sampler with the adjusted weights
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(dataset.indices), replacement=True)

    # Create DataLoader with the sampler
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=0)

# Function to evaluate model on a dataset
def evaluate_model(model, filepath, indices, lock=None, batch_size=1024):
    """Evaluates a model on a dataset and calculates various metrics.
    
    Args:
        model: The trained model to evaluate
        filepath (str): Path to the HDF5 file
        indices (list): List of indices to use for evaluation
        lock: Multiprocessing lock if needed
        batch_size (int): Batch size for evaluation
        
    Returns:
        dict: Dictionary containing evaluation metrics
    """
    dataset = HDF5Dataset(filepath, indices, lock)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    all_y_true = []
    all_y_pred = []
    all_y_scores = []
    
    try:
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.numpy()
            y_batch = y_batch.numpy()
            
            y_pred = model.predict(X_batch)
            y_scores = model.predict_proba(X_batch)[:, 1]  # Probability for positive class
            
            all_y_true.extend(y_batch)
            all_y_pred.extend(y_pred)
            all_y_scores.extend(y_scores)
            
        all_y_true = np.array(all_y_true)
        all_y_pred = np.array(all_y_pred)
        all_y_scores = np.array(all_y_scores)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(all_y_true, all_y_pred),
            'precision': precision_score(all_y_true, all_y_pred, zero_division=0),
            'auroc': roc_auc_score(all_y_true, all_y_scores),
            'auprc': average_precision_score(all_y_true, all_y_scores)
        }
        
        return metrics
    
    finally:
        del dataset  # Clean up resources

# Batch training function
def batch_training(model, loss_func, filepath, train_indices, imbalanced=False, lock=None, custom_print=print, batch_size=1024, epochs=5, val_size=0.2):
    # print("Max index:", max(train_indices))
    """_summary_

    Args:
        model (model): model to train (like LR XGBoost etc.)
        loss_func (func):loss function to calc new weights
        filepath (string):file with the train data
        train_indices (int): indices of samples to train o from data file
        imbalanced (bollian): is data imbalenced or not
        lock (multiprocess lock): if there are multi process, use lock to read safely from files    
        custom_print (func):in case of multi processing, custom print prints out the process first. 
        batch_size (int, optional): batch size Defaults to 1028.
        epochs (int, optional): num epochs Defaults to 5.
        val_size (float, optional): portion of training data to use for validation. Defaults to 0.2.

    Returns:
        _type_: trained model
    """
    # Split train_indices into training and validation sets
    train_subset_indices, val_indices = train_test_split(train_indices, test_size=val_size, random_state=42)
    custom_print(f"Training on {len(train_subset_indices)} samples, validating on {len(val_indices)} samples")

    # Create DataLoader for training
    dataset = HDF5Dataset(filepath, train_subset_indices, lock)
    if imbalanced:
        dataloader = create_weighted_dataloader(dataset, batch_size)
    else:
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    try:
        for epoch in range(epochs):
            start_time = time.time()  # Start the timer
            custom_print(f"Started epoch: {epoch + 1}")
            epoch_loss = 0.0
            epoch_accuracy = 0.0
            batch_count = 0

            for X_batch, y_batch in dataloader:
                # Convert tensors to numpy arrays
                # custom_print(f"batch number {batch_count}")
                X_batch = X_batch.numpy()
                y_batch = y_batch.numpy()

                # Train model on current batch
                model.partial_fit(X_batch, y_batch, classes=[0,1])
                # custom_print(f"finshed batch: {batch_count}")

                # Calculate loss and accuracy for this batch
                y_pred = model.predict(X_batch)
                batch_loss = loss_func(y_batch, model.predict_proba(X_batch))
                batch_accuracy = accuracy_score(y_batch, y_pred)

                # Accumulate loss and accuracy
                epoch_loss += batch_loss
                epoch_accuracy += batch_accuracy
                batch_count += 1

            # Average loss and accuracy for the epoch
            avg_loss = epoch_loss / batch_count
            avg_accuracy = epoch_accuracy / batch_count
            custom_print(f"Epoch {epoch + 1} - Loss: {avg_loss:.4f}, Accuracy: {avg_accuracy:.4f}") 
            
            # Calculate and report train set metrics after each epoch
            train_metrics = evaluate_model(model, filepath, train_subset_indices, lock, batch_size)
            custom_print(f"Train Metrics - Precision: {train_metrics['precision']:.4f}, "
                         f"AUROC: {train_metrics['auroc']:.4f}, AUPRC: {train_metrics['auprc']:.4f}")
            
            # Calculate and report validation metrics
            val_metrics = evaluate_model(model, filepath, val_indices, lock, batch_size)
            custom_print(f"Validation Metrics - Precision: {val_metrics['precision']:.4f}, "
                         f"AUROC: {val_metrics['auroc']:.4f}, AUPRC: {val_metrics['auprc']:.4f}")
            
            end_time = time.time()  # End the timer
            epoch_duration = end_time - start_time  # Calculate duration
            custom_print(f"Epoch completed in {epoch_duration:.2f} seconds.")

    finally:
        del dataset  # Ensure resources are cleaned up

    return model