import os
import cv2
import glob
import json
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
try:
    from skimage.feature import hog
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

GENUINE_DIR  = "data/genuine"
FORGED_DIR   = "data/forged"
MODEL_DIR    = "models"
OUTPUT_DIR   = "output"
IMG_SIZE     = (128, 256)    # height, width
HOG_NBINS    = 9
SVM_C        = 10
SVM_KERNEL   = 'rbf'
TEST_SIZE    = 0.2
RANDOM_STATE = 42

def preprocess_signature(img_path):
    """
    Load an image and apply preprocessing steps to isolate the signature.
    
    Args:
        img_path (str): Path to the image file.
        
    Returns:
        np.ndarray: Clean binary image.
    """
    # Load image as grayscale
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        # Raise FileNotFoundError if image cannot be loaded
        raise FileNotFoundError(f"Cannot load image at path: {img_path}")
        
    # Resize to 128x256 (height x width) — standard for signatures
    img_resized = cv2.resize(img, (IMG_SIZE[1], IMG_SIZE[0]))
    
    # Otsu threshold to get binary (black ink on white background)
    _, binary = cv2.threshold(img_resized, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Apply morphological closing to connect broken strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    # Invert if background is dark (check mean pixel value)
    if np.mean(closed) > 127:
        closed = cv2.bitwise_not(closed)
        
    # Return clean binary image
    return closed

def extract_hog_features(img):
    """
    Extract Histogram of Oriented Gradients (HOG) features from the image.
    
    Args:
        img (np.ndarray): Preprocessed binary image.
        
    Returns:
        np.ndarray: Flattened HOG descriptor array.
    """
    # Use cv2.HOGDescriptor with specified parameters
    hog_descriptor = cv2.HOGDescriptor(
        _winSize=(IMG_SIZE[1], IMG_SIZE[0]),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=HOG_NBINS
    )
    
    # Compute and return HOG descriptor as flat numpy array
    hog_features = hog_descriptor.compute(img).flatten()
    
    # Comment explaining: HOG captures stroke direction and edge patterns
    return hog_features

def extract_hu_moments(img):
    """
    Extract Hu Moments from the image for shape description.
    
    Args:
        img (np.ndarray): Preprocessed binary image.
        
    Returns:
        np.ndarray: Flattened array of 7 log-transformed Hu Moments.
    """
    # cv2.moments() on binary image
    moments = cv2.moments(img)
    
    # cv2.HuMoments() -> flatten to 7 values
    hu_moments = cv2.HuMoments(moments).flatten()
    
    # Apply log transform: -sign(h)*log10(abs(h)+1e-10) for numerical stability
    hu_moments_log = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-10)
    
    # Comment explaining: Hu Moments capture overall shape regardless of size/rotation — good for signature outline
    return hu_moments_log

def extract_features(img_path):
    """
    Extract and combine HOG and Hu Moments features for a given image.
    
    Args:
        img_path (str): Path to the image file.
        
    Returns:
        np.ndarray: Combined feature vector.
    """
    # Calls preprocess_signature
    img = preprocess_signature(img_path)
    
    # Calls extract_hog_features -> hog_feat (vector)
    hog_feat = extract_hog_features(img)
    
    # Calls extract_hu_moments -> hu_feat (7 values)
    hu_feat = extract_hu_moments(img)
    
    # Concatenates: np.concatenate([hog_feat, hu_feat])
    combined_features = np.concatenate([hog_feat, hu_feat])
    
    # Comment: combined features give both local texture and global shape
    return combined_features

def build_dataset(genuine_dir, forged_dir):
    """
    Build the dataset by scanning directories and extracting features.
    
    Args:
        genuine_dir (str): Directory containing genuine signatures.
        forged_dir (str): Directory containing forged signatures.
        
    Returns:
        tuple: (X (feature matrix), y (labels), filenames list)
    """
    X = []
    y = []
    filenames = []
    
    extensions = ('*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif')
    
    genuine_files = []
    forged_files = []
    for ext in extensions:
        genuine_files.extend(glob.glob(os.path.join(genuine_dir, ext)))
        forged_files.extend(glob.glob(os.path.join(forged_dir, ext)))
        
    total_genuine = len(genuine_files)
    total_forged = len(forged_files)
    
    # Scan genuine/ for files -> label 0
    for i, file_path in enumerate(genuine_files):
        try:
            # Extract features for each image
            feat = extract_features(file_path)
            X.append(feat)
            y.append(0)
            filenames.append(os.path.basename(file_path))
            # Progress counter
            if (i + 1) % 10 == 0 or (i + 1) == total_genuine:
                print(f"Processing genuine: {i+1}/{total_genuine}")
        except Exception as e:
            # Skip and print warning for any corrupted/unreadable file
            print(f"WARNING: Skipping {file_path} due to error: {e}")

    # Scan forged/ for files -> label 1
    for i, file_path in enumerate(forged_files):
        try:
            # Extract features for each image
            feat = extract_features(file_path)
            X.append(feat)
            y.append(1)
            filenames.append(os.path.basename(file_path))
            # Progress counter
            if (i + 1) % 10 == 0 or (i + 1) == total_forged:
                print(f"Processing forged: {i+1}/{total_forged}")
        except Exception as e:
            # Skip and print warning for any corrupted/unreadable file
            print(f"WARNING: Skipping {file_path} due to error: {e}")

    # Print dataset summary
    print(f"Dataset: {len([l for l in y if l == 0])} genuine, {len([l for l in y if l == 1])} forged signatures")
    
    return np.array(X), np.array(y), filenames

def train_svm(X, y):
    """
    Train SVM model with RBF kernel on the extracted features.
    
    Args:
        X (np.ndarray): Feature matrix.
        y (np.ndarray): Labels.
        
    Returns:
        tuple: (model, scaler, metrics dict, X_test, y_test)
    """
    # Train/test split: 80/20, random_state=42, stratified
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    
    # StandardScaler -> fit on X_train, transform both sets
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # SVC(kernel='rbf', C=10, gamma='scale', probability=True)
    model = SVC(kernel=SVM_KERNEL, C=SVM_C, gamma='scale', probability=True, random_state=RANDOM_STATE)
    
    # Fit SVM on training set
    model.fit(X_train_scaled, y_train)
    
    # Evaluate on test set
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    cr = classification_report(y_test, y_pred, zero_division=0)
    
    metrics = {
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1-score': f1,
        'Confusion Matrix': cm,
        'Classification Report': cr
    }
    
    # Print full metrics table
    print("\n--- Model Evaluation Metrics ---")
    print(f"Accuracy:  {acc * 100:.1f}%")
    print(f"Precision: {prec * 100:.1f}%")
    print(f"Recall:    {rec * 100:.1f}%")
    print(f"F1-Score:  {f1 * 100:.1f}%")
    print("\nConfusion Matrix (Rows=Actual, Cols=Predicted):")
    print("                 Predicted Genuine   Predicted Forged")
    print(f"Actual Genuine   {cm[0][0]:<19} {cm[0][1]}")
    print(f"Actual Forged    {cm[1][0]:<19} {cm[1][1]}")
    print("\nClassification Report:")
    print(cr)
    
    # Save trained model + scaler to models/svm_model.pkl using joblib
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, 'svm_model.pkl')
    try:
        joblib.dump({'model': model, 'scaler': scaler}, model_path)
    except Exception as e:
        print(f"Error saving model: {e}")
        
    return model, scaler, metrics, X_test, y_test

def predict_signature(img_path, model=None, scaler=None):
    """
    Predict whether a signature is genuine or forged.
    
    Args:
        img_path (str): Path to the image file.
        model: Trained SVM model.
        scaler: Fitted StandardScaler.
        
    Returns:
        tuple: (label_str, confidence_pct)
    """
    # If model/scaler None: auto-load from models/svm_model.pkl
    if model is None or scaler is None:
        model_path = os.path.join(MODEL_DIR, 'svm_model.pkl')
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}. Please train the model first.")
        data = joblib.load(model_path)
        model = data['model']
        scaler = data['scaler']
        
    # Extract features from img_path
    features = extract_features(img_path)
    
    # Scale features
    features_scaled = scaler.transform([features])
    
    # Predict: 0=Genuine, 1=Forged
    pred = model.predict(features_scaled)[0]
    
    # Get probability scores: model.predict_proba()
    probs = model.predict_proba(features_scaled)[0]
    
    confidence_pct = probs[pred] * 100
    label_str = "GENUINE" if pred == 0 else "FORGED"
    
    # Print result
    if pred == 0:
        print(f"Result: {label_str} (confidence: {confidence_pct:.1f}%)")
    else:
        print(f"Result: {label_str} (confidence: {confidence_pct:.1f}%)")
        
    return label_str, confidence_pct

def visualize_prediction(img_path, model=None, scaler=None, save=True):
    """
    Visualize the prediction with original image, preprocessed image, and HOG features.
    
    Args:
        img_path (str): Path to the image file.
        model: Trained SVM model.
        scaler: Fitted StandardScaler.
        save (bool): Whether to save the visualization to disk.
    """
    filename = os.path.basename(img_path)
    label_str, confidence_pct = predict_signature(img_path, model, scaler)
    
    # 1x3 matplotlib figure, dark background #0f1117
    plt.style.use('dark_background')
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor('#0f1117')
    for ax in axes:
        ax.set_facecolor('#0f1117')
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_color('white')
            
    # Panel 1: Original image
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title("1. Input Signature", color='white')
    axes[0].axis('off')
    
    # Panel 2: Preprocessed binary
    binary_img = preprocess_signature(img_path)
    axes[1].imshow(binary_img, cmap='gray')
    axes[1].set_title("2. Preprocessed", color='white')
    axes[1].axis('off')
    
    # Panel 3: HOG visualization
    if HAS_SKIMAGE:
        _, hog_image = hog(binary_img, orientations=HOG_NBINS, pixels_per_cell=(8, 8),
                           cells_per_block=(16, 16), visualize=True)
        axes[2].imshow(hog_image, cmap='hot')
    else:
        hog_features = extract_hog_features(binary_img)
        grid_size = int(np.ceil(np.sqrt(len(hog_features))))
        padded_features = np.pad(hog_features, (0, grid_size**2 - len(hog_features)))
        hog_image = padded_features.reshape((grid_size, grid_size))
        axes[2].imshow(hog_image, cmap='hot')
    axes[2].set_title("3. HOG Features", color='white')
    axes[2].axis('off')
    
    # Super title
    title_color = 'green' if label_str == "GENUINE" else 'red'
    icon = "✓" if label_str == "GENUINE" else "✗"
    fig.suptitle(f"{label_str} {icon} | confidence: {confidence_pct:.1f}%", color=title_color, fontsize=16, weight='bold')
    
    # Save
    if save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        out_path = os.path.join(OUTPUT_DIR, f"{os.path.splitext(filename)[0]}_result.png")
        try:
            plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor(), edgecolor='none')
        except Exception as e:
            print(f"Error saving visualization: {e}")
            
    # All matplotlib figures closed after saving
    plt.close(fig)

def visualize_pipeline(img_path, save=True):
    """
    Visualize the entire feature extraction pipeline for an image.
    
    Args:
        img_path (str): Path to the image file.
        save (bool): Whether to save the visualization to disk.
    """
    filename = os.path.basename(img_path)
    
    # 2x3 matplotlib figure, dark background #0f1117
    plt.style.use('dark_background')
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.patch.set_facecolor('#0f1117')
    axes = axes.flatten()
    for ax in axes:
        ax.set_facecolor('#0f1117')
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_color('white')
            
    # Load original
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot load image at path: {img_path}")
        
    img_resized = cv2.resize(img, (IMG_SIZE[1], IMG_SIZE[0]))
    
    # Otsu
    _, binary = cv2.threshold(img_resized, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Morph
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    if np.mean(closed) > 127:
        closed = cv2.bitwise_not(closed)
        
    # Panel 1: Original grayscale
    axes[0].imshow(img_resized, cmap='gray')
    axes[0].set_title("Original Grayscale", color='white')
    axes[0].axis('off')
    
    # Panel 2: Otsu threshold binary
    axes[1].imshow(binary, cmap='gray')
    axes[1].set_title("Otsu Threshold", color='white')
    axes[1].axis('off')
    
    # Panel 3: Morphological closing result
    axes[2].imshow(closed, cmap='gray')
    axes[2].set_title("Morphological Closing", color='white')
    axes[2].axis('off')
    
    # Panel 4: HOG feature heatmap
    if HAS_SKIMAGE:
        _, hog_image = hog(closed, orientations=HOG_NBINS, pixels_per_cell=(8, 8),
                           cells_per_block=(16, 16), visualize=True)
        axes[3].imshow(hog_image, cmap='jet')
    else:
        hog_features = extract_hog_features(closed)
        grid_size = int(np.ceil(np.sqrt(len(hog_features))))
        padded_features = np.pad(hog_features, (0, grid_size**2 - len(hog_features)))
        hog_image = padded_features.reshape((grid_size, grid_size))
        axes[3].imshow(hog_image, cmap='jet')
    axes[3].set_title("HOG Feature Heatmap", color='white')
    axes[3].axis('off')
    
    # Panel 5: Hu Moments bar chart
    hu_feats = extract_hu_moments(closed)
    axes[4].bar(range(1, 8), hu_feats, color='cyan')
    axes[4].set_title("Hu Moments (Log)", color='white')
    axes[4].set_xlabel("Moment", color='white')
    axes[4].set_ylabel("Value", color='white')
    
    # Panel 6: Final prediction
    try:
        label_str, conf = predict_signature(img_path)
        axes[5].text(0.5, 0.5, f"{label_str}\n{conf:.1f}%", fontsize=24, 
                     ha='center', va='center', color='green' if label_str=="GENUINE" else 'red')
    except Exception as e:
        axes[5].text(0.5, 0.5, "Model Not\nTrained", fontsize=20, ha='center', va='center', color='gray')
    axes[5].axis('off')
    axes[5].set_title("Prediction", color='white')
    
    # Title
    fig.suptitle(f"Signature Forgery Detection Pipeline | {filename}", color='white', fontsize=18)
    plt.tight_layout()
    
    # Save
    if save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        out_path = os.path.join(OUTPUT_DIR, f"{os.path.splitext(filename)[0]}_pipeline.png")
        try:
            plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor(), edgecolor='none')
        except Exception as e:
            print(f"Error saving pipeline visualization: {e}")
            
    # Close
    plt.close(fig)

def run_batch_predict(folder_path, model=None, scaler=None):
    """
    Run prediction on all images in a folder and save results.
    
    Args:
        folder_path (str): Path to folder containing signature images.
        model: Trained SVM model.
        scaler: Fitted StandardScaler.
    """
    if not os.path.exists(folder_path):
        print(f"Folder not found: {folder_path}")
        return
        
    # Auto-load model if needed
    if model is None or scaler is None:
        model_path = os.path.join(MODEL_DIR, 'svm_model.pkl')
        if not os.path.exists(model_path):
            raise FileNotFoundError("Model not found. Train first.")
        data = joblib.load(model_path)
        model = data['model']
        scaler = data['scaler']

    extensions = ('*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif')
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(folder_path, ext)))
        
    results = []
    
    print("\n--- Batch Prediction Results ---")
    print(f"{'Filename':<30} | {'Prediction':<10} | {'Confidence':<10}")
    print("-" * 55)
    
    for f in files:
        try:
            label, conf = predict_signature(f, model, scaler)
            results.append({
                "filename": os.path.basename(f),
                "path": f,
                "prediction": label,
                "confidence": conf
            })
            print(f"{os.path.basename(f):<30} | {label:<10} | {conf:.1f}%")
        except Exception as e:
            print(f"Error predicting {f}: {e}")
            
    # Save output/batch_results.json
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    try:
        with open(os.path.join(OUTPUT_DIR, 'batch_results.json'), 'w') as f_out:
            json.dump(results, f_out, indent=4)
    except Exception as e:
        print(f"Error saving json: {e}")
        
    # Save output/batch_results_visualization.png
    if results:
        n = len(results)
        cols = 4
        rows = (n + cols - 1) // cols
        
        plt.style.use('dark_background')
        fig, axes = plt.subplots(rows, cols, figsize=(cols*4, rows*3))
        fig.patch.set_facecolor('#0f1117')
        if n == 1:
            axes = np.array([axes])
        axes = axes.flatten()
        
        for i, res in enumerate(results):
            ax = axes[i]
            img = cv2.imread(res['path'], cv2.IMREAD_GRAYSCALE)
            ax.imshow(img, cmap='gray')
            color = 'green' if res['prediction'] == 'GENUINE' else 'red'
            ax.set_title(f"{res['prediction']} ({res['confidence']:.1f}%)", color=color)
            ax.axis('off')
            
        for i in range(len(results), len(axes)):
            axes[i].axis('off')
            
        plt.tight_layout()
        try:
            plt.savefig(os.path.join(OUTPUT_DIR, 'batch_results_visualization.png'), dpi=150, facecolor=fig.get_facecolor(), edgecolor='none')
        except Exception as e:
            print(f"Error saving batch visualization: {e}")
        plt.close(fig)

def run_full_pipeline():
    """
    Run the full end-to-end pipeline: build dataset, train SVM, visualize results.
    """
    os.makedirs(GENUINE_DIR, exist_ok=True)
    os.makedirs(FORGED_DIR, exist_ok=True)
    
    # Check if data exists
    gen_count = len(glob.glob(os.path.join(GENUINE_DIR, '*.*')))
    forged_count = len(glob.glob(os.path.join(FORGED_DIR, '*.*')))
    
    if gen_count == 0 and forged_count == 0:
        print("Dataset folders are empty. Please add images to data/genuine and data/forged")
        print("Or run python demo.py to use synthetic data.")
        return
        
    # build_dataset
    X, y, filenames = build_dataset(GENUINE_DIR, FORGED_DIR)
    
    if len(X) == 0:
        print("No valid images found for training.")
        return
        
    # train_svm
    model, scaler, metrics, _, _ = train_svm(X, y)
    
    # visualize results on a few images
    print("\nGenerating visualizations...")
    sample_files = glob.glob(os.path.join(GENUINE_DIR, '*.*'))[:1] + glob.glob(os.path.join(FORGED_DIR, '*.*'))[:1]
    for f in sample_files:
        visualize_pipeline(f)
        visualize_prediction(f, model, scaler)
        
    print("Full pipeline complete.")

if __name__ == "__main__":
    run_full_pipeline()
