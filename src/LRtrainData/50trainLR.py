import h5py
import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
import joblib
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import log_loss
import batch_train as bt
import multiprocessing


# File paths
hdf5_file = "data/data.h5"
# Lock for file access (for the use of multi-process)
file_lock = multiprocessing.Lock()


def run_training_50_50(num_model, model_name, hdf5_file, train_indices, test_indices,  batch_size=1024, epochs=5):

    def custom_print(*args, **kwargs):
        print(f"[Process {num_model}] ", *args, **kwargs)

    # Initialize the SGDClassifier and loss function:
    model = SGDClassifier(loss='log_loss', penalty='l2', alpha=0.5, max_iter=1, warm_start=True, learning_rate="constant", eta0=0.005)
    loss_func = log_loss
    custom_print("Start training:")
    model = bt.batch_training(model, loss_func, hdf5_file, train_indices, True, file_lock)
    custom_print("Finished training")
    # the indices need to be sorted to access from original file
    with file_lock:
        #load the test data
        with h5py.File(hdf5_file, 'r') as f:
            features = f['X'][:]  # Load all the feature data into memory
            labels = f['y'][:]    # Load all the label data into memory
            X_test = features[test_indices]  # Use test indices to slice the features
            y_test = labels[test_indices]    # Use test indices to slice the labels


    if X_test.shape[0] > 0:
        #get evaluations
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        proba_test = model.predict_proba(X_test)[:, 1]  # Probabilities for positive class
        aupr = average_precision_score(y_test, proba_test)
        auroc = roc_auc_score(y_test, proba_test)

        custom_print(f"Number of Test Samples: {len(y_test)}")
        custom_print(f"Accuracy: {accuracy:.2f}")
        custom_print(f"AUPR: {aupr:.4f}")
        custom_print(f"AUROC: {auroc:.4f}")
    else:
        custom_print(f"Error: Test set is empty, skipping prediction step.")
    # create obj to save info into model file
    metadata = {
        'epochs': epochs,
        'batch_size': batch_size,
        'auroc': auroc,
        'aupr': aupr
    }
    with file_lock:

            #save model to file
        joblib.dump({
                'model': model,
                'metadata': metadata
            }, f'50Models/LR_{model_name}.pkl')

#load indices for two models
first_model_train = np.load('../first_balanced.npy')
first_model_test = np.load('../second_balanced.npy')
second_model_train = np.load('../second_balanced.npy')
second_model_test = np.load('../first_balanced.npy')

# print(f"First Model Train Indices: {len(first_model_train)} {first_model_train[:10]}")
# print(f"First Model Test Indices: {len(first_model_test)} {first_model_test[:10]}")
# print(f"Second Model Train Indices: {len(second_model_train)} {second_model_train[:10]}")
# print(f"Second Model Test Indices: {len(second_model_test)} {second_model_test[:10]}")

# train two models: switch between indices, one time as test and one time as train
run_training_50_50(1, "Random_LR_model1", hdf5_file, first_model_train, first_model_test)
run_training_50_50(2, "Random_LR_model2", hdf5_file, second_model_train, second_model_test)

