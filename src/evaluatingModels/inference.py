import os
import h5py
import torch
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from typing import List, Any, Union
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score

class UniversalModelLoader:
    @staticmethod
    def load_model(model_path: str):
        try:
            if model_path.endswith(('.pt', '.pth', '.pkl')):
                try:
                    model = torch.load(model_path, map_location='cpu', weights_only=True)
                    if isinstance(model, dict):
                        return model, {}, 'torch_state_dict'
                    if hasattr(model, 'eval'):
                        model.eval()
                    return model, {}, 'torch_model'
                except Exception:
                    pass
            try:
                loaded_data = joblib.load(model_path)
                if isinstance(loaded_data, dict) and 'model' in loaded_data:
                    return loaded_data['model'], loaded_data.get('metadata', {}), 'joblib'
                return loaded_data, {}, 'joblib'
            except Exception:
                pass
            raise ValueError(f"Could not load model from {model_path}")
        except Exception as e:
            print(f"Error loading model {model_path}: {e}")
            return None, {}, None

def load_guides_or_indices(file_path: str) -> Union[List[str], np.ndarray]:
    if file_path.endswith('.npy'):
        try:
            return np.load(file_path)
        except Exception as e:
            print(f"Error loading indices from {file_path}: {e}")
            return np.array([])
    else:
        try:
            with open(file_path, 'r') as file:
                return [guide.strip() for guide in file.read().split(',') if guide.strip()]
        except Exception as e:
            print(f"Error loading guides: {e}")
            return []

def predict_with_model(model: Any, X: np.ndarray, load_method: str) -> np.ndarray:
    try:
        if load_method in ['torch_model', 'torch_state_dict']:
            if isinstance(model, dict):
                raise ValueError("Cannot predict with raw state dict. Model reconstruction needed.")
            if not isinstance(X, torch.Tensor):
                X = torch.tensor(X, dtype=torch.float32)
            model.eval()
            with torch.no_grad():
                outputs = model(X)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                return (torch.sigmoid(outputs).flatten() if outputs.shape[1] == 1 else torch.softmax(outputs, dim=1)[:, 1]).numpy()

        elif load_method == 'joblib':
            # Handle XGBoost Booster (low-level API)
            if isinstance(model, xgb.Booster):
                dmatrix = xgb.DMatrix(X)
                return model.predict(dmatrix)

            # Handle sklearn-style XGBoost model
            if hasattr(model, 'predict_proba'):
                return model.predict_proba(X)[:, 1]
            return model.predict(X)

        raise ValueError(f"Unable to make predictions with model of type {type(model)}")

    except Exception as e:
        print(f"Prediction error: {e}")
        return np.array([])

def run_universal_inference(file_path: str, model_paths: List[str], h5_file: str, data_csv_file: str, output_file: str):
    data_csv = pd.read_csv(data_csv_file, encoding='ISO-8859-1')
    indices_or_guides = load_guides_or_indices(file_path)

    use_indices = isinstance(indices_or_guides, np.ndarray)
    
    if use_indices and indices_or_guides.size == 0:
        print("No valid indices found. Exiting.")
        return
    if not use_indices and not indices_or_guides:
        print("No valid guides found. Exiting.")
        return

    models = {os.path.basename(p): UniversalModelLoader.load_model(p) for p in model_paths}
    models = {name: info for name, info in models.items() if info[0] is not None}
    if not models:
        print("No valid models loaded. Exiting.")
        return

    sample_details, model_predictions = [], {name: [] for name in models.keys()}
    all_true_labels = []

    if use_indices:
        matching_indices = indices_or_guides.tolist()
        matching_samples = data_csv.iloc[matching_indices]
    else:
        matching_samples = data_csv[data_csv['target'].isin(indices_or_guides)]
        matching_indices = matching_samples.index.tolist()

    if matching_samples.empty:
        print("No matching samples found.")
        return

    true_labels = matching_samples['label'].tolist()
    try:
        with h5py.File(h5_file, 'r') as f:
            X_matching = f['X'][matching_indices]
    except Exception as e:
        print(f"Error loading data chunk: {e}")
        return

    for model_name, (model, _, load_method) in models.items():
        try:
            predictions = predict_with_model(model, X_matching, load_method)
            model_predictions[model_name].extend(predictions)
            if model_name == list(models.keys())[0]:
                sample_details.extend([
                    {'target': row['target'], 'offtarget_sequence': row['offtarget_sequence'], 'prediction': pred}
                    for row, pred in zip(matching_samples.to_dict('records'), predictions)
                ])
        except Exception as e:
            print(f"Error predicting with model {model_name}: {e}")

    all_true_labels.extend(true_labels)

    try:
        with open(output_file, 'w') as f:
            f.write("--- Model Performance Metrics ---\n")
            f.write(f"Input Source: {file_path}\n\n")
            for model_name, predictions in model_predictions.items():
                binary_preds = (np.array(predictions) > 0.5).astype(int)
                try:
                    accuracy = accuracy_score(all_true_labels, binary_preds)
                    auroc = roc_auc_score(all_true_labels, predictions)
                    auprc = average_precision_score(all_true_labels, predictions)
                    f.write(f"Model: {model_name}\n")
                    f.write(f"Accuracy: {accuracy:.4f}\n")
                    f.write(f"AUROC: {auroc:.4f}\n")
                    f.write(f"AUPRC: {auprc:.4f}\n\n")
                except Exception as e:
                    print(f"Error computing metrics for {model_name}: {e}")

        sample_df = pd.DataFrame(sample_details)
        sample_df['binary_prediction'] = (sample_df['prediction'] > 0.5).astype(int)
        sample_df.to_csv(output_file, mode='a', index=False)
        print(f"Inference completed! Results saved to {output_file}")
    except Exception as e:
        print(f"Error saving results: {e}")

def main():
    import sys
    if len(sys.argv) < 5:
        print("Usage: python inference.py <guide_or_index_file> <output_file> <model_path1> <model_path2> ...")
        sys.exit(1)
    input_file = sys.argv[2]
    output_file = sys.argv[3]
    model_paths = sys.argv[4:]
    # check with what data are we doinf inference, the original one or the new with features
    if sys.argv[1] == '0':
        Datah5 = "../LRtrainData/data/data.h5";
        DataCsv = "../LRtrainData/data/OTS_T_info.csv"
    else : 
        Datah5 = "..\LRtrainData\data\data_features.h5";
        DataCsv = "../LRtrainData/data/OTS_T_info_features.csv"
    run_universal_inference(input_file, model_paths, Datah5, DataCsv, output_file)

if __name__ == "__main__":
    main()
