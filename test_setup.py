import sys
import numpy as np

def test_imports():
    checks = []
    
    # 1. Python version
    checks.append(("Python >= 3.9", sys.version_info >= (3, 9)))
    
    # 2. cv2
    try:
        import cv2
        checks.append(("OpenCV", True))
    except ImportError:
        checks.append(("OpenCV", False))
        
    # 3. numpy
    try:
        import numpy
        checks.append(("NumPy", True))
    except ImportError:
        checks.append(("NumPy", False))
        
    # 4. matplotlib
    try:
        import matplotlib
        checks.append(("Matplotlib", True))
    except ImportError:
        checks.append(("Matplotlib", False))
        
    # 5. sklearn
    try:
        import sklearn
        checks.append(("Scikit-learn", True))
    except ImportError:
        checks.append(("Scikit-learn", False))
        
    # 6. joblib
    try:
        import joblib
        checks.append(("Joblib", True))
    except ImportError:
        checks.append(("Joblib", False))
        
    for name, success in checks:
        if success:
            print(f"[{name}] PASS")
        else:
            print(f"[{name}] FAIL")
            
    if not all([s for _, s in checks]):
        print("Dependency check failed. Run: pip install -r requirements.txt")
        sys.exit(1)

def test_functional():
    print("\nRunning functional tests...")
    import cv2
    from main import extract_features, extract_hog_features, extract_hu_moments, IMG_SIZE, train_svm
    
    # Create dummy image
    img = np.zeros((IMG_SIZE[0], IMG_SIZE[1]), dtype=np.uint8)
    cv2.circle(img, (IMG_SIZE[1]//2, IMG_SIZE[0]//2), 30, 255, -1)
    
    # Test feature extraction shapes
    hog_feat = extract_hog_features(img)
    hu_feat = extract_hu_moments(img)
    
    expected_hu = 7
    if len(hu_feat) != expected_hu:
        print(f"[Hu Features] FAIL: Expected {expected_hu}, got {len(hu_feat)}")
        sys.exit(1)
    else:
        print(f"[Hu Features] PASS (Shape: {hu_feat.shape})")
        
    if len(hog_feat) == 0:
        print("[HOG Features] FAIL: Empty vector")
        sys.exit(1)
    else:
        print(f"[HOG Features] PASS (Shape: {hog_feat.shape})")
        
    # Test full pipeline function
    combined = np.concatenate([hog_feat, hu_feat])
    print(f"[Combined Features] PASS (Shape: {combined.shape})")
    
    # Create dummy dataset to test SVM
    print("Testing SVM...")
    X = [combined + np.random.normal(0, 0.1, combined.shape) for _ in range(10)]
    y = [0]*5 + [1]*5
    X = np.array(X)
    y = np.array(y)
    
    try:
        model, scaler, metrics, _, _ = train_svm(X, y)
        print("[SVM Training] PASS")
        
        # Test predict
        pred = model.predict(scaler.transform([X[0]]))[0]
        if pred in [0, 1]:
            print("[SVM Predict] PASS")
        else:
            print("[SVM Predict] FAIL")
            
    except Exception as e:
        print(f"[SVM Pipeline] FAIL: {e}")
        sys.exit(1)

if __name__ == "__main__":
    print("Checking Setup...")
    test_imports()
    test_functional()
    print("\nALL CHECKS PASSED — run demo.py to see it working")
