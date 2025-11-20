import os
import subprocess

# make sure you change the paths to match your desire (commented on lines to make sure 'MAKE SURE')
# Paths (this script runs from evaluatingModels)
script_dir = os.path.abspath(os.path.dirname(__file__))
guides_dir = os.path.join(script_dir, "guides_2") # MAKE SURE
output_dir = os.path.join(script_dir, "models_for_guides")

# Model paths relative to evaluatingModels
model1 = os.path.join("..", "XGtrainData", "50Models", "XGBoost_randGuideSplit2.pkl") # MAKE SURE
model2 = os.path.join("..", "XGtrainData", "50Models", "XGBoost_randGuideSplit2_balanced.pkl") # MAKE SURE

# Run inference for each guide file
for filename in os.listdir(guides_dir):
    if filename.endswith(".txt"):
        guide_path = os.path.join("guides_2", filename)  # MAKE SURE
        output_name = f"{os.path.splitext(filename)[0]}_noFeatures.csv"
        output_path = os.path.join("models_for_guides", output_name)

        command = [
            "python", "inference.py", "0",
            guide_path,
            output_path,
            model1,
            model2
        ]

        print(f"\n🔹 Running inference for {filename}...")
        try:
            result = subprocess.run(command, capture_output=True, text=True)
            print(result.stdout)
            if result.stderr:
                print("⚠️ Errors:\n", result.stderr)
        except Exception as e:
            print(f"🔥 Failed to run inference for {filename}: {e}")
