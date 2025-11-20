import joblib
file = 'C:/Users/Maayan/Documents/studies/final_project/logistic_regression-/src/XGtrainData/50Models/XGBoost_without_prob_guide_2_balanced.pkl'
# Load the pickle file
model_data = joblib.load(file)

# View the contents of the model
print(model_data)
model = model_data['model']
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
