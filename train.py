import os
import glob
from main import build_dataset, train_svm, GENUINE_DIR, FORGED_DIR, MODEL_DIR

def run_train():
    """
    Standalone training script that checks for data, builds the dataset,
    trains the SVM, prints metrics, and saves the model.
    """
    os.makedirs(GENUINE_DIR, exist_ok=True)
    os.makedirs(FORGED_DIR, exist_ok=True)
    
    # 1. Check data/genuine/ and data/forged/ have images
    gen_files = glob.glob(os.path.join(GENUINE_DIR, '*.*'))
    forg_files = glob.glob(os.path.join(FORGED_DIR, '*.*'))
    
    if len(gen_files) == 0 or len(forg_files) == 0:
        print("Error: Missing data.")
        print(f"Genuine folder '{GENUINE_DIR}' has {len(gen_files)} images.")
        print(f"Forged folder '{FORGED_DIR}' has {len(forg_files)} images.")
        print("Please add images or run demo.py to generate synthetic data.")
        return
        
    # 2. Print dataset stats (count per class, image dimensions found)
    import cv2
    sample_img = cv2.imread(gen_files[0], cv2.IMREAD_GRAYSCALE)
    if sample_img is not None:
        dims = sample_img.shape
    else:
        dims = "Unknown"
        
    print("--- Dataset Stats ---")
    print(f"Genuine Signatures: {len(gen_files)}")
    print(f"Forged Signatures: {len(forg_files)}")
    print(f"Sample Image Dimensions found: {dims}")
    
    # 3. Run build_dataset with progress bar (print every 10 images)
    print("\n--- Building Dataset ---")
    X, y, filenames = build_dataset(GENUINE_DIR, FORGED_DIR)
    
    # 4. Run train_svm
    print("\n--- Training SVM ---")
    model, scaler, metrics, _, _ = train_svm(X, y)
    
    # 5. Metrics are already printed in train_svm as specified, we can just print completion message
    # 6. Model is already saved in train_svm
    # 7. Print message
    print("\nModel saved. Run: python main.py to test on new signatures")

if __name__ == "__main__":
    run_train()
