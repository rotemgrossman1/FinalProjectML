import h5py
import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
import joblib
import xgboost as xgb
import multiprocessing

# File paths
hdf5_file = "../LRtrainData/data/data.h5"
hdf5_file_features = "../LRtrainData/data/data_features.h5"

# Lock for file access (for the use of multi-process)
file_lock = multiprocessing.Lock()


def run_training_50_50(num_model, model_name, hdf5_file, train_indices, test_indices, epochs=5):

    def custom_print(*args, **kwargs):
        print(f"[Process {num_model}] ", *args, **kwargs)

    custom_print("Start training:")

    # Load the training data
    with file_lock:
        with h5py.File(hdf5_file, 'r') as f:
            features = f['X'][:]  # Load all the feature data into memory
            labels = f['y'][:]    # Load all the label data into memory
            X_train = features[train_indices]  # Use train indices to slice the features
            y_train = labels[train_indices]    # Use train indices to slice the labels

    # Print out the size of the training data
    custom_print(f"Training data size: {X_train.shape[0]} samples, {X_train.shape[1]} features")

    # Convert the data to DMatrix format, which is the internal data structure used by XGBoost
    dtrain = xgb.DMatrix(X_train, label=y_train)

    # Set the parameters for the XGBoost model
    params = {
        'objective': 'binary:logistic',  # For binary classification
        'eval_metric': 'logloss',        # Logarithmic loss
        'learning_rate': 0.1,
        'max_depth': 10,
        # 'subsample': 0.8,
        # 'colsample_bytree': 0.8,
        # 'lambda': 1,
        # 'alpha': 0
    }

    # Train the model
    custom_print("Training XGBoost model...")
    model = xgb.train(params, dtrain, num_boost_round=1000)

    custom_print("Finished training")

    # Load the test data
    with file_lock:
        with h5py.File(hdf5_file, 'r') as f:
            features = f['X'][:]  # Load all the feature data into memory
            labels = f['y'][:]    # Load all the label data into memory
            X_test = features[test_indices]  # Use test indices to slice the features
            y_test = labels[test_indices]    # Use test indices to slice the labels

    # Create DMatrix for the test data
    dtest = xgb.DMatrix(X_test)

    # Get predictions
    y_pred = model.predict(dtest)
    predictions = (y_pred > 0.5).astype(int)  # Binary classification (0 or 1)

    # Evaluate the model
    accuracy = accuracy_score(y_test, predictions)
    aupr = average_precision_score(y_test, y_pred)
    auroc = roc_auc_score(y_test, y_pred)

    custom_print(f"Number of Test Samples: {len(y_test)}")
    custom_print(f"Accuracy: {accuracy:.2f}")
    custom_print(f"AUPR: {aupr:.4f}")
    custom_print(f"AUROC: {auroc:.4f}")

    # Create metadata object to save information into the model file
    metadata = {
        'epochs': epochs,
        'auroc': auroc,
        'aupr': aupr
    }

    # Save the model and metadata
    with file_lock:
        joblib.dump({
            'model': model,
            'metadata': metadata
        }, f'50Models/XGBoost_{model_name}.pkl')


# Load indices for two models
first_model_train = np.load('../randomSplitNoOverlap/Test_guides_1_indices_balanced.npy')
first_model_test = np.load('../randomSplitNoOverlap/Test_guides_2_indices.npy')
second_model_train = np.load('../randomSplitNoOverlap/Test_guides_2_indices_balanced.npy')
second_model_test = np.load('../randomSplitNoOverlap/Test_guides_1_indices.npy')

# Train two models: switching between indices
run_training_50_50(1, "randGuideSplit1_balanced", hdf5_file, first_model_train, first_model_test)
run_training_50_50(2,  "randGuideSplit2_balanced", hdf5_file, second_model_train, second_model_test)

run_training_50_50(1, "randGuideSplit1_balanced_features", hdf5_file_features, first_model_train, first_model_test)
run_training_50_50(2,  "randGuideSplit2_balanced_features", hdf5_file_features, second_model_train, second_model_test)

