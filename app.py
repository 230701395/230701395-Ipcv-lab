import os
from flask import Flask, request, jsonify, render_template
import uuid
from werkzeug.utils import secure_filename
import traceback

import base64
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
import numpy as np

# Import the prediction function from the existing main.py
from main import predict_signature, HAS_SKIMAGE, extract_hog_features, preprocess_signature
if HAS_SKIMAGE:
    from skimage.feature import hog

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload size
app.config['UPLOAD_FOLDER'] = 'temp_uploads'

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

@app.route('/')
def index():
    """Render the main UI."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and return prediction along with HOG heatmap."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400
        
    if file:
        try:
            # Secure the filename and create a unique temp path
            filename = secure_filename(file.filename)
            unique_filename = f"{uuid.uuid4().hex}_{filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            
            # Save file temporarily
            file.save(filepath)
            
            # Run prediction from main.py
            # predict_signature auto-loads model if None are passed
            label_str, confidence_pct = predict_signature(filepath)
            
            # Generate HOG heatmap base64
            binary_img = preprocess_signature(filepath)
            fig, ax = plt.subplots(figsize=(4, 4))
            fig.patch.set_facecolor('#0f1117')
            ax.set_facecolor('#0f1117')
            
            if HAS_SKIMAGE:
                _, hog_image = hog(binary_img, orientations=9, pixels_per_cell=(8, 8),
                                   cells_per_block=(16, 16), visualize=True)
                ax.imshow(hog_image, cmap='hot')
            else:
                hog_features = extract_hog_features(binary_img)
                grid_size = int(np.ceil(np.sqrt(len(hog_features))))
                padded_features = np.pad(hog_features, (0, grid_size**2 - len(hog_features)))
                hog_image = padded_features.reshape((grid_size, grid_size))
                ax.imshow(hog_image, cmap='hot')
                
            ax.axis('off')
            
            buf = io.BytesIO()
            plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0, facecolor=fig.get_facecolor(), edgecolor='none')
            buf.seek(0)
            hog_base64 = base64.b64encode(buf.read()).decode('utf-8')
            plt.close(fig)
            
            # Clean up the temporary file
            if os.path.exists(filepath):
                os.remove(filepath)
                
            return jsonify({
                'prediction': label_str,
                'confidence': confidence_pct,
                'hog_heatmap': hog_base64,
                'success': True
            })
            
        except FileNotFoundError as fnf_err:
            return jsonify({'error': str(fnf_err), 'success': False}), 500
        except Exception as e:
            traceback.print_exc()
            return jsonify({'error': f"An error occurred during prediction: {str(e)}", 'success': False}), 500

@app.route('/metrics', methods=['GET'])
def metrics():
    """Return the confusion matrix metrics."""
    try:
        with open('output/metrics.json', 'r') as f:
            data = json.load(f)
        return jsonify(data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Run the Flask app on port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
