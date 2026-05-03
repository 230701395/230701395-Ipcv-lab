import os
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from main import build_dataset, GENUINE_DIR, FORGED_DIR, MODEL_DIR, TEST_SIZE, RANDOM_STATE, OUTPUT_DIR

def run():
    print("Building dataset to calculate metrics...")
    X, y, filenames = build_dataset(GENUINE_DIR, FORGED_DIR)
    
    if len(X) == 0:
        print("No data found!")
        return
        
    print("Splitting data (same random_state=42 as training)...")
    _, X_test, _, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    
    model_path = os.path.join(MODEL_DIR, 'svm_model.pkl')
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please train first.")
        return
        
    print("Loading model and scaler...")
    data = joblib.load(model_path)
    model = data['model']
    scaler = data['scaler']
    
    print("Evaluating...")
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
    
    cm = confusion_matrix(y_test, y_pred)
    
    # cm[0][0] = True Negative (Genuine predicted as Genuine)
    # cm[0][1] = False Positive (Genuine predicted as Forged)
    # cm[1][0] = False Negative (Forged predicted as Genuine)
    # cm[1][1] = True Positive (Forged predicted as Forged)
    
    metrics_data = {
        "confusion_matrix": {
            "true_genuine": int(cm[0][0]),
            "false_forged": int(cm[0][1]),
            "false_genuine": int(cm[1][0]),
            "true_forged": int(cm[1][1])
        }
    }
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_file = os.path.join(OUTPUT_DIR, 'metrics.json')
    with open(out_file, 'w') as f:
        json.dump(metrics_data, f, indent=4)
        
    print(f"Metrics saved to {out_file}")
    print("Confusion Matrix:")
    print(f"[{cm[0][0]}, {cm[0][1]}]")
    print(f"[{cm[1][0]}, {cm[1][1]}]")

if __name__ == "__main__":
    run()
