import os
import cv2
import numpy as np
import random
import glob
from main import build_dataset, train_svm, visualize_pipeline, visualize_prediction, IMG_SIZE, GENUINE_DIR, FORGED_DIR, OUTPUT_DIR

def make_genuine_signature(seed):
    """
    Generate a synthetic genuine signature.
    
    Args:
        seed (int): Random seed for reproducibility.
        
    Returns:
        str: Path to saved image.
    """
    np.random.seed(seed)
    random.seed(seed)
    
    # 128x256 white image
    img = np.ones((IMG_SIZE[0], IMG_SIZE[1]), dtype=np.uint8) * 255
    
    # Draw a realistic-looking cursive signature
    num_strokes = random.randint(2, 4)
    for _ in range(num_strokes):
        num_points = random.randint(5, 15)
        # Generate random control points
        points = []
        x = random.randint(20, 50)
        y = random.randint(60, 100)
        for _ in range(num_points):
            points.append([x, y])
            x += random.randint(10, 30)
            y += random.randint(-20, 20)
            y = np.clip(y, 20, 100)
            if x > 230:
                break
        
        pts = np.array(points, np.int32)
        pts = pts.reshape((-1, 1, 2))
        
        # cv2.polylines with bezier-like curves simulated by splines or simple lines
        thickness = random.randint(1, 3)
        cv2.polylines(img, [pts], isClosed=False, color=0, thickness=thickness, lineType=cv2.LINE_AA)
        
        # Optional small loops/flourishes
        if random.random() > 0.5:
            center = (random.randint(50, 200), random.randint(40, 90))
            axes = (random.randint(5, 20), random.randint(5, 10))
            cv2.ellipse(img, center, axes, random.randint(0, 180), 0, 360, color=0, thickness=thickness)
            
    # Add slight gaussian blur (1,1) for realism
    img = cv2.GaussianBlur(img, (3, 3), 1)
    
    # Save to data/genuine/
    os.makedirs(GENUINE_DIR, exist_ok=True)
    out_path = os.path.join(GENUINE_DIR, f"genuine_{seed:03d}.png")
    cv2.imwrite(out_path, img)
    return out_path

def make_forged_signature(genuine_img_path, seed):
    """
    Take a genuine signature and apply random subtle distortions to simulate forgery.
    
    Args:
        genuine_img_path (str): Path to genuine image.
        seed (int): Random seed for reproducibility.
        
    Returns:
        str: Path to saved forged image.
    """
    np.random.seed(seed + 1000)
    random.seed(seed + 1000)
    
    # Take a genuine signature
    img = cv2.imread(genuine_img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read {genuine_img_path}")
        
    h, w = img.shape
    
    # Slight rotation: cv2.getRotationMatrix2D ±5 degrees
    angle = random.uniform(-5.0, 5.0)
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderValue=255)
    
    # Slight scaling: resize by 0.95-1.05 factor
    scale = random.uniform(0.95, 1.05)
    new_w, new_h = int(w * scale), int(h * scale)
    img_scaled = cv2.resize(img, (new_w, new_h))
    
    # Pad or crop to restore original size
    res = np.ones((h, w), dtype=np.uint8) * 255
    start_y = max(0, (h - new_h) // 2)
    start_x = max(0, (w - new_w) // 2)
    
    crop_y1 = max(0, (new_h - h) // 2)
    crop_x1 = max(0, (new_w - w) // 2)
    
    copy_h = min(h, new_h)
    copy_w = min(w, new_w)
    
    res[start_y:start_y+copy_h, start_x:start_x+copy_w] = img_scaled[crop_y1:crop_y1+copy_h, crop_x1:crop_x1+copy_w]
    img = res
    
    # Add minor stroke thickness variation using morphological operations
    if random.random() > 0.5:
        kernel = np.ones((2, 2), np.uint8)
        # Erode to make lines thicker (since ink is black / 0)
        img = cv2.erode(img, kernel, iterations=1)
    else:
        kernel = np.ones((2, 2), np.uint8)
        # Dilate to make lines thinner
        img = cv2.dilate(img, kernel, iterations=1)
        
    # Save to data/forged/
    os.makedirs(FORGED_DIR, exist_ok=True)
    out_path = os.path.join(FORGED_DIR, f"forged_{seed:03d}.png")
    cv2.imwrite(out_path, img)
    return out_path

def run_demo():
    print("Generating synthetic signatures...")
    genuine_paths = []
    
    # Generate: 40 genuine + 40 forged signatures (seeds 1-40)
    for i in range(1, 41):
        g_path = make_genuine_signature(i)
        genuine_paths.append(g_path)
        make_forged_signature(g_path, i)
        
    print("Synthetic data generation complete.")
    
    # 1. Run build_dataset
    print("\n--- 1. Building Dataset ---")
    X, y, filenames = build_dataset(GENUINE_DIR, FORGED_DIR)
    print(f"Feature matrix shape: {X.shape}")
    
    # 2. Run train_svm
    print("\n--- 2. Training SVM ---")
    model, scaler, metrics, X_test, y_test = train_svm(X, y)
    
    # 3. Run visualize_pipeline on 1 genuine + 1 forged sample
    print("\n--- 3. Visualizing Pipeline ---")
    gen_sample = os.path.join(GENUINE_DIR, "genuine_001.png")
    forged_sample = os.path.join(FORGED_DIR, "forged_001.png")
    visualize_pipeline(gen_sample, save=True)
    visualize_pipeline(forged_sample, save=True)
    print("Pipeline visualizations saved.")
    
    # 4. Run visualize_prediction on 3 genuine + 3 forged samples
    print("\n--- 4. Visualizing Predictions ---")
    for i in range(1, 4):
        visualize_prediction(os.path.join(GENUINE_DIR, f"genuine_{i:03d}.png"), model, scaler, save=True)
        visualize_prediction(os.path.join(FORGED_DIR, f"forged_{i:03d}.png"), model, scaler, save=True)
    print("Prediction visualizations saved.")
    
    # 5. List output/ folder contents with file sizes
    print("\n--- 5. Output Directory Contents ---")
    out_files = os.listdir(OUTPUT_DIR)
    for f in out_files:
        fpath = os.path.join(OUTPUT_DIR, f)
        size_kb = os.path.getsize(fpath) / 1024
        print(f"{f:<40} : {size_kb:.1f} KB")
        
    # 6. Print accuracy achieved
    print("\n--- 6. Accuracy ---")
    print(f"Accuracy Achieved: {metrics['Accuracy'] * 100:.1f}%")
    
    # 7. Print completion message
    print("\nDEMO COMPLETE — your forgery detector works!")

if __name__ == "__main__":
    run_demo()
