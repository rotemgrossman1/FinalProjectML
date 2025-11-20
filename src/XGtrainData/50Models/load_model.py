import joblib
import xgboost as xgb

# Load the saved model file
model_file = 'XGBoost_without_prob_guide_2_balanced.pkl'

model_data = joblib.load(model_file)

# Extract the Booster object
model = model_data['model']

# Print Feature Importances
print("Feature Importances:")
importance = model.get_score(importance_type='weight')  # You can also use 'gain' or 'cover'
for feature, importance_value in importance.items():
    print(f"Feature: {feature}, Importance: {importance_value}")

# Print the Raw Tree Dump
print("\nTree Dump (Raw Trees):")
tree_dump = model.get_dump()
for i, tree in enumerate(tree_dump):
    print(f"\nTree {i + 1}:\n")
    print(tree)
