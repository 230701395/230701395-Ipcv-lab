import os
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, precision_recall_curve, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from main import build_dataset, GENUINE_DIR, FORGED_DIR, OUTPUT_DIR, RANDOM_STATE, TEST_SIZE

def run_evaluation():
    """
    Run full evaluation suite for the report.
    Includes Feature Ablation, Kernel Comparison, Threshold Sensitivity,
    and Confusion Matrix Visualization.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    report_lines = ["--- EVALUATION REPORT ---"]
    
    # Check data
    print("Building dataset for evaluation...")
    X, y, filenames = build_dataset(GENUINE_DIR, FORGED_DIR)
    
    if len(X) == 0:
        print("No data available for evaluation. Run demo.py first.")
        return
        
    X_train_full, X_test_full, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    
    # HOG dimensions depends on image size, assume Hu moments are last 7 features
    hu_dim = 7
    hog_dim = X.shape[1] - hu_dim
    
    report_lines.append(f"Total dataset size: {len(y)}")
    report_lines.append(f"HOG feature dimension: {hog_dim}")
    report_lines.append(f"Hu Moments dimension: {hu_dim}")
    report_lines.append(f"Combined dimension: {X.shape[1]}\n")
    
    # ---------------------------------------------------------
    # Experiment 1 — Feature Ablation
    # ---------------------------------------------------------
    print("\n--- Experiment 1: Feature Ablation ---")
    report_lines.append("--- Experiment 1: Feature Ablation ---")
    
    feature_sets = {
        'HOG-only': (X_train_full[:, :hog_dim], X_test_full[:, :hog_dim]),
        'Hu-only': (X_train_full[:, hog_dim:], X_test_full[:, hog_dim:]),
        'HOG+Hu': (X_train_full, X_test_full)
    }
    
    ablation_results = []
    
    for name, (X_tr, X_te) in feature_sets.items():
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_te_scaled = scaler.transform(X_te)
        
        model = SVC(kernel='rbf', C=10, gamma='scale', random_state=RANDOM_STATE)
        model.fit(X_tr_scaled, y_train)
        preds = model.predict(X_te_scaled)
        
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, zero_division=0)
        ablation_results.append((name, acc, f1))
        
    print(f"{'Feature Set':<15} | {'Accuracy':<10} | {'F1':<10}")
    report_lines.append(f"{'Feature Set':<15} | {'Accuracy':<10} | {'F1':<10}")
    for name, acc, f1 in ablation_results:
        line = f"{name:<15} | {acc*100:5.1f}%     | {f1*100:5.1f}%"
        print(line)
        report_lines.append(line)
        
    # Save output/feature_ablation.png
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor('#0f1117')
    ax.set_facecolor('#0f1117')
    ax.tick_params(colors='white')
    for spine in ax.spines.values(): spine.set_color('white')
    
    names = [r[0] for r in ablation_results]
    accs = [r[1]*100 for r in ablation_results]
    f1s = [r[2]*100 for r in ablation_results]
    
    x_pos = np.arange(len(names))
    width = 0.35
    ax.bar(x_pos - width/2, accs, width, label='Accuracy', color='royalblue')
    ax.bar(x_pos + width/2, f1s, width, label='F1 Score', color='orange')
    ax.set_ylabel('Percentage (%)', color='white')
    ax.set_title('Feature Ablation Study', color='white')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(names, color='white')
    ax.legend()
    try:
        plt.savefig(os.path.join(OUTPUT_DIR, 'feature_ablation.png'), dpi=150, facecolor=fig.get_facecolor(), edgecolor='none')
    except Exception as e:
        print(f"Error saving feature_ablation.png: {e}")
    plt.close(fig)
    
    # ---------------------------------------------------------
    # Experiment 2 — SVM Kernel Comparison
    # ---------------------------------------------------------
    print("\n--- Experiment 2: SVM Kernel Comparison ---")
    report_lines.append("\n--- Experiment 2: SVM Kernel Comparison ---")
    
    scaler_full = StandardScaler()
    X_train_scaled = scaler_full.fit_transform(X_train_full)
    X_test_scaled = scaler_full.transform(X_test_full)
    
    kernels = ['linear', 'rbf', 'poly']
    kernel_results = []
    
    print(f"{'Kernel':<10} | {'Accuracy':<10} | {'Training Time':<15}")
    report_lines.append(f"{'Kernel':<10} | {'Accuracy':<10} | {'Training Time':<15}")
    
    for k in kernels:
        t0 = time.time()
        model = SVC(kernel=k, C=10, gamma='scale', random_state=RANDOM_STATE)
        model.fit(X_train_scaled, y_train)
        train_time = time.time() - t0
        
        preds = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, preds)
        
        kernel_results.append((k, acc, train_time))
        line = f"{k:<10} | {acc*100:5.1f}%     | {train_time:.4f} sec"
        print(line)
        report_lines.append(line)
        
    # Save output/kernel_comparison.png
    fig, ax1 = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor('#0f1117')
    ax1.set_facecolor('#0f1117')
    ax1.tick_params(colors='white')
    for spine in ax1.spines.values(): spine.set_color('white')
    
    k_names = [r[0] for r in kernel_results]
    k_accs = [r[1]*100 for r in kernel_results]
    k_times = [r[2] for r in kernel_results]
    
    ax1.bar(k_names, k_accs, color='mediumseagreen')
    ax1.set_ylabel('Accuracy (%)', color='mediumseagreen')
    ax1.set_ylim([0, 105])
    for tl in ax1.get_yticklabels(): tl.set_color('mediumseagreen')
    
    ax2 = ax1.twinx()
    ax2.plot(k_names, k_times, color='crimson', marker='o', linewidth=2)
    ax2.set_ylabel('Training Time (sec)', color='crimson')
    for tl in ax2.get_yticklabels(): tl.set_color('crimson')
    
    ax1.set_title('SVM Kernel Comparison', color='white')
    try:
        plt.savefig(os.path.join(OUTPUT_DIR, 'kernel_comparison.png'), dpi=150, facecolor=fig.get_facecolor(), edgecolor='none')
    except Exception as e:
        print(f"Error saving kernel_comparison.png: {e}")
    plt.close(fig)
    
    # ---------------------------------------------------------
    # Experiment 3 — Threshold Sensitivity
    # ---------------------------------------------------------
    print("\n--- Experiment 3: Threshold Sensitivity ---")
    
    model_prob = SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=RANDOM_STATE)
    model_prob.fit(X_train_scaled, y_train)
    probs = model_prob.predict_proba(X_test_scaled)[:, 1] # Probability of Forged
    
    precisions, recalls, thresholds = precision_recall_curve(y_test, probs)
    
    # Save output/pr_curve.png
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor('#0f1117')
    ax.set_facecolor('#0f1117')
    ax.tick_params(colors='white')
    for spine in ax.spines.values(): spine.set_color('white')
    
    ax.plot(recalls, precisions, color='cyan', linewidth=2)
    ax.set_xlabel('Recall (Sensitivity to Forgeries)', color='white')
    ax.set_ylabel('Precision (Accuracy of Forgery Flags)', color='white')
    ax.set_title('Precision-Recall Curve', color='white')
    try:
        plt.savefig(os.path.join(OUTPUT_DIR, 'pr_curve.png'), dpi=150, facecolor=fig.get_facecolor(), edgecolor='none')
    except Exception as e:
        print(f"Error saving pr_curve.png: {e}")
    plt.close(fig)
    
    # ---------------------------------------------------------
    # Experiment 4 — Confusion Matrix Visualization
    # ---------------------------------------------------------
    print("--- Experiment 4: Confusion Matrix Visualization ---")
    
    preds_final = model_prob.predict(X_test_scaled)
    cm = confusion_matrix(y_test, preds_final)
    
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor('#0f1117')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Genuine', 'Forged'],
                yticklabels=['Genuine', 'Forged'], ax=ax)
    
    ax.set_xlabel('Predicted Label', color='black') # seaborn overrides, but text inside is dark on light bg
    ax.set_ylabel('Actual Label', color='black')
    ax.set_title('Confusion Matrix (RBF Kernel)', color='white')
    try:
        plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), dpi=150, facecolor=fig.get_facecolor(), edgecolor='none')
    except Exception as e:
        print(f"Error saving confusion_matrix.png: {e}")
    plt.close(fig)
    
    # ---------------------------------------------------------
    # Save Evaluation Report
    # ---------------------------------------------------------
    report_lines.append("\n--- Recommendation ---")
    report_lines.append("Best Configuration: RBF Kernel with HOG+Hu combined features.")
    report_lines.append("Notes on Tradeoff: ")
    report_lines.append("False Positives (Genuine rejected): Annoying for user, delays transactions.")
    report_lines.append("False Negatives (Forged accepted): Dangerous, causes financial loss.")
    report_lines.append("Depending on the domain, decision threshold can be adjusted using predict_proba.")
    
    try:
        with open(os.path.join(OUTPUT_DIR, 'evaluation_report.txt'), 'w') as f:
            f.write('\n'.join(report_lines))
    except Exception as e:
        print(f"Error saving report: {e}")
        
    print("\nEvaluation complete. All 4 experiment plots saved to output/")

if __name__ == "__main__":
    run_evaluation()
