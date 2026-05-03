=========================================================
SIGNATURE FORGERY DETECTION PROJECT
=========================================================
Author: Naveen Raj S
Roll No: 2116230701395
Subject: Computer Vision & Image Processing
Topic No: 34
Topic Title: Signature Forgery Detection
Algorithm: HOG + Hu Moments + SVM Forgery Detector
=========================================================

QUICK START
---------------------------------------------------------
1. Install dependencies:
   pip install -r requirements.txt

2. Run the synthetic data demo to see it working:
   python demo.py

3. Predict on a new signature:
   python main.py

INSTALLATION
---------------------------------------------------------
Ensure you have Python 3.9+ installed.
Run: pip install -r requirements.txt
This will install OpenCV, NumPy, Matplotlib, scikit-learn, and joblib.

DATASET SETUP
---------------------------------------------------------
We use the CEDAR Signature Dataset containing 2640 signatures (55 signers x 24 genuine + 24 forged).
1. Download for free from: cedar.buffalo.edu/NIJ/data
2. After downloading, structure your folders as follows:
   data/genuine/  <-- Place all genuine .png images here
   data/forged/   <-- Place all forged .png images here
If you don't have the dataset, run `python demo.py` to generate synthetic signatures automatically.

HOW TO TRAIN
---------------------------------------------------------
To train the SVM model on your dataset:
Run: python train.py
This will read images, extract HOG + Hu Moment features, train an SVM, print evaluation metrics, and save the trained model to models/svm_model.pkl.

HOW TO PREDICT A NEW SIGNATURE
---------------------------------------------------------
To test on a new batch of signatures, place them in a folder and run:
python main.py
It will load the trained model, evaluate the pipeline, and save visualizations to the output/ folder.

ALGORITHM EXPLAINED
---------------------------------------------------------
Step 1: Preprocessing
  - Resize: Normalizes input to 128x256.
  - Otsu Thresholding: Separates the dark ink from the white paper background automatically.
  - Morphological Closing: Connects broken stroke lines, improving shape integrity.

Step 2: HOG (Histogram of Oriented Gradients) features
  - Captures stroke directions and local edge patterns.
  - Extremely useful for signatures because the exact flow and angle of pen strokes differ between genuine signers and forgers.

Step 3: Hu Moments
  - 7 statistical values calculated from image moments.
  - Capture the global shape outline of the signature.
  - Invariant to translation, scale, and rotation, which is vital as signatures vary in size and angle.

Step 4: Feature concatenation
  - We combine HOG (local texture) and Hu Moments (global shape).
  - This dual approach provides a robust representation that catches both macro-level shape errors and micro-level hesitation strokes by forgers.

Step 5: SVM with RBF kernel
  - SVM handles high-dimensional feature spaces well.
  - The RBF kernel allows for non-linear decision boundaries, crucial for the complex distributions of signature features.
  - 'C' parameter controls the penalty for misclassification, 'gamma' handles the influence of single training examples.

TUNING GUIDE
---------------------------------------------------------
- SVM_C: Increase if the model underfits (too many false negatives), decrease if it overfits.
- IMG_SIZE: Increasing resolution captures finer detail but exponentially increases HOG feature length and training time.
- HOG_NBINS: Increasing captures finer gradient orientations but may introduce noise. Standard is 9.

OUTPUT FILES EXPLAINED
---------------------------------------------------------
Check the output/ directory after running scripts:
- *_result.png: Original, preprocessed, and HOG feature visualizations with final prediction.
- *_pipeline.png: Full 6-panel breakdown of the feature extraction and prediction process.
- batch_results.json: Raw prediction data for batch testing.
- evaluation_report.txt: Comprehensive study of the model's performance under different conditions.

REPORT TIPS
---------------------------------------------------------
- Include screenshots of the 6-panel pipeline visualizations.
- Use the feature ablation and kernel comparison graphs to justify algorithm choices.
- Discuss the PR-curve to explain the tradeoff between false positives and false negatives.
