document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const uploadSection = document.getElementById('upload-section');
    const loadingSection = document.getElementById('loading-section');
    const resultsSection = document.getElementById('results-section');
    const resetBtn = document.getElementById('reset-btn');
    
    // Results Elements
    const previewImage = document.getElementById('preview-image');
    const hogHeatmapImage = document.getElementById('hog-heatmap-image');
    const predictionCard = document.getElementById('prediction-card');
    const statusIcon = document.getElementById('status-icon');
    const predictionLabel = document.getElementById('prediction-label');
    const confidenceValue = document.getElementById('confidence-value');
    const progressBarFill = document.getElementById('progress-bar-fill');

    // Confusion Matrix Elements
    const cmTrueGenuine = document.getElementById('cm-true-genuine');
    const cmFalseForged = document.getElementById('cm-false-forged');
    const cmFalseGenuine = document.getElementById('cm-false-genuine');
    const cmTrueForged = document.getElementById('cm-true-forged');

    // Fetch Metrics on Load
    fetchMetrics();

    // Drag and Drop Events
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, highlight, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, unhighlight, false);
    });

    function highlight(e) {
        dropZone.classList.add('drag-active');
    }

    function unhighlight(e) {
        dropZone.classList.remove('drag-active');
    }

    // Handle File Drop
    dropZone.addEventListener('drop', handleDrop, false);

    function handleDrop(e) {
        let dt = e.dataTransfer;
        let files = dt.files;
        handleFiles(files);
    }

    // Handle File Input Change
    fileInput.addEventListener('change', function() {
        handleFiles(this.files);
    });

    function handleFiles(files) {
        if (files.length > 0) {
            const file = files[0];
            
            // Validate file type
            if (!file.type.match('image.*')) {
                alert('Please upload an image file (PNG, JPG, JPEG)');
                return;
            }

            // Preview the original image
            const reader = new FileReader();
            reader.onload = (e) => {
                previewImage.src = e.target.result;
            };
            reader.readAsDataURL(file);

            // Set placeholder for HOG Heatmap
            hogHeatmapImage.src = '';
            hogHeatmapImage.style.opacity = '0';

            // Upload the file
            uploadFile(file);
        }
    }

    function uploadFile(file) {
        // UI State transition
        uploadSection.classList.add('hidden');
        loadingSection.classList.remove('hidden');

        // Prepare form data
        const formData = new FormData();
        formData.append('file', file);

        // Send request
        fetch('/predict', {
            method: 'POST',
            body: formData
        })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                showResults(data.prediction, data.confidence, data.hog_heatmap);
            } else {
                alert('Error: ' + data.error);
                resetUI();
            }
        })
        .catch(error => {
            console.error('Error:', error);
            alert('An error occurred while communicating with the server.');
            resetUI();
        });
    }

    function showResults(prediction, confidence, hogBase64) {
        // Hide loading, show results
        loadingSection.classList.add('hidden');
        resultsSection.classList.remove('hidden');

        // Set HOG Heatmap Image
        if (hogBase64) {
            hogHeatmapImage.src = 'data:image/png;base64,' + hogBase64;
            // Fade in the heatmap
            hogHeatmapImage.style.transition = 'opacity 0.5s ease-in';
            setTimeout(() => { hogHeatmapImage.style.opacity = '1'; }, 100);
        }

        // Reset previous classes
        predictionCard.classList.remove('genuine', 'forged');
        
        // Update values
        predictionLabel.textContent = prediction.toUpperCase();
        confidenceValue.textContent = confidence.toFixed(1) + '%';
        
        // Timeout to allow DOM update before starting progress bar transition
        setTimeout(() => {
            progressBarFill.style.width = confidence + '%';
        }, 100);

        // Styling based on prediction
        if (prediction.toUpperCase() === 'GENUINE') {
            predictionCard.classList.add('genuine');
            statusIcon.innerHTML = '<i class="fa-solid fa-circle-check"></i>';
        } else {
            predictionCard.classList.add('forged');
            statusIcon.innerHTML = '<i class="fa-solid fa-circle-xmark"></i>';
        }
    }

    function fetchMetrics() {
        fetch('/metrics')
            .then(res => res.json())
            .then(data => {
                if(data.confusion_matrix) {
                    cmTrueGenuine.textContent = data.confusion_matrix.true_genuine;
                    cmFalseForged.textContent = data.confusion_matrix.false_forged;
                    cmFalseGenuine.textContent = data.confusion_matrix.false_genuine;
                    cmTrueForged.textContent = data.confusion_matrix.true_forged;
                }
            })
            .catch(err => {
                console.error("Could not load metrics: ", err);
            });
    }

    function resetUI() {
        // Reset file input
        fileInput.value = '';
        
        // Reset progress bar
        progressBarFill.style.width = '0%';
        
        // UI State transition
        resultsSection.classList.add('hidden');
        loadingSection.classList.add('hidden');
        uploadSection.classList.remove('hidden');
    }

    // Reset button event
    resetBtn.addEventListener('click', resetUI);
});
