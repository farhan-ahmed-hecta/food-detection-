document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const tabButtons = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');
    const sampleCards = document.querySelectorAll('.sample-card');
    
    // Status elements
    const statusPill = document.getElementById('model-status-pill');
    const statusText = document.getElementById('model-status-text');
    const pendingBanner = document.getElementById('training-pending-banner');
    
    // Output elements
    const emptyState = document.getElementById('empty-state');
    const outputContainer = document.getElementById('output-container');
    const annotatedImage = document.getElementById('annotated-image');
    const detectedClassTitle = document.getElementById('detected-class-title');
    const foodDescription = document.getElementById('food-description');
    const confidenceBadge = document.getElementById('confidence-percentage');
    const tagLabel = document.getElementById('tag-label');
    const probabilityBars = document.getElementById('probability-bars');
    const spinner = document.getElementById('processing-spinner');
    
    // Webcam elements
    const startWebcamBtn = document.getElementById('start-webcam-btn');
    const captureWebcamBtn = document.getElementById('capture-webcam-btn');
    const webcamVideo = document.getElementById('webcam-video');
    const webcamCanvas = document.getElementById('webcam-canvas');
    const webcamPlaceholder = document.getElementById('webcam-placeholder');
    let webcamStream = null;

    // Modal elements
    const guideModal = document.getElementById('guide-modal');
    const guideModalBtn = document.getElementById('guide-modal-btn');

    if (guideModalBtn && guideModal) {
        guideModalBtn.addEventListener('click', () => {
            guideModal.style.display = 'flex';
        });
        guideModal.addEventListener('click', (e) => {
            if (e.target === guideModal) {
                guideModal.style.display = 'none';
            }
        });
    }

    // Check system & model status on load
    checkStatus();

    // Tab switching
    tabButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            tabButtons.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));
            
            btn.classList.add('active');
            const targetId = btn.getAttribute('data-tab');
            document.getElementById(targetId).classList.add('active');

            if (targetId !== 'webcam-tab' && webcamStream) {
                stopWebcam();
            }
        });
    });

    // File Drop Zone events
    dropZone.addEventListener('click', () => fileInput.click());
    
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('drag-over');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('drag-over');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('drag-over');
        if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            handleFileUpload(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
        }
    });

    // Quick Sample clicks
    sampleCards.forEach(card => {
        card.addEventListener('click', () => {
            const className = card.getAttribute('data-class');
            fetchSamplePrediction(className);
        });
    });

    // Webcam handlers
    startWebcamBtn.addEventListener('click', async () => {
        try {
            webcamStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
            webcamVideo.srcObject = webcamStream;
            webcamVideo.style.display = 'block';
            captureWebcamBtn.style.display = 'inline-block';
            webcamPlaceholder.style.display = 'none';
        } catch (err) {
            alert('Could not access webcam: ' + err.message);
        }
    });

    captureWebcamBtn.addEventListener('click', () => {
        if (!webcamVideo.videoWidth) return;
        webcamCanvas.width = webcamVideo.videoWidth;
        webcamCanvas.height = webcamVideo.videoHeight;
        const ctx = webcamCanvas.getContext('2d');
        ctx.drawImage(webcamVideo, 0, 0, webcamCanvas.width, webcamCanvas.height);
        
        const base64Data = webcamCanvas.toDataURL('image/jpeg');
        sendPredictionRequest({ image_base64: base64Data });
    });

    function stopWebcam() {
        if (webcamStream) {
            webcamStream.getTracks().forEach(track => track.stop());
            webcamStream = null;
            webcamVideo.style.display = 'none';
            captureWebcamBtn.style.display = 'none';
            webcamPlaceholder.style.display = 'block';
        }
    }

    // Handle file upload
    function handleFileUpload(file) {
        if (!file.type.startsWith('image/')) {
            alert('Please select a valid image file (JPG, PNG).');
            return;
        }

        const reader = new FileReader();
        reader.onload = (e) => {
            const base64Data = e.target.result;
            sendPredictionRequest({ image_base64: base64Data });
        };
        reader.readAsDataURL(file);
    }

    // Sample prediction
    async function fetchSamplePrediction(className) {
        showLoading(true);
        try {
            const res = await fetch(`/api/sample_predict?class=${encodeURIComponent(className)}`);
            const data = await res.json();
            if (data.error) {
                alert('Sample Prediction Error: ' + data.error);
                return;
            }
            displayResults(data);
        } catch (err) {
            alert('Error running sample prediction: ' + err.message);
        } finally {
            showLoading(false);
        }
    }

    // API Prediction request
    async function sendPredictionRequest(payload) {
        showLoading(true);
        try {
            const res = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            const data = await res.json();
            if (data.error) {
                alert('Prediction Error: ' + data.error);
                return;
            }
            displayResults(data);
        } catch (err) {
            alert('Server error: ' + err.message);
        } finally {
            showLoading(false);
        }
    }

    // Display prediction result
    function displayResults(data) {
        emptyState.style.display = 'none';
        outputContainer.style.display = 'flex';

        annotatedImage.src = data.annotated_image;
        detectedClassTitle.textContent = data.top_class.replace('_', ' ');
        confidenceBadge.textContent = `${(data.confidence).toFixed(1)}%`;
        tagLabel.textContent = `${data.top_class.toUpperCase()} DETECTED`;
        
        const foodDescriptions = {
            'pizza': 'Savory Italian dish consisting of a round, flattened dough base with cheese, sauce, and toppings.',
            'hamburger': 'Classic sandwich consisting of one or more cooked patties inside a sliced bread roll.',
            'french_fries': 'Crisp, golden-brown deep-fried potato strips seasoned with salt.',
            'ice_cream': 'Sweetened frozen food typically eaten as a snack or dessert made from dairy milk.',
            'omelette': 'Dish made from beaten eggs fried with butter or oil in a frying pan.',
            'sushi': 'Japanese dish of prepared vinegared rice served with raw or cooked seafood and vegetables.'
        };

        if (data.demo_mode) {
            foodDescription.innerHTML = `<span style="color: #f85149; font-weight: 600;">⚠️ Demo Mode:</span> Model file (<code>best.pt</code>) or <code>ultralytics</code> library pending. Showing sample preview.`;
        } else {
            foodDescription.textContent = foodDescriptions[data.top_class] || 'YOLOv8 classified food object with Green Bounding Border.';
        }

        renderProbabilities(data.probabilities || []);
    }

    function renderProbabilities(probs) {
        probabilityBars.innerHTML = '';
        probs.forEach((item, index) => {
            const isTop = index === 0;
            const row = document.createElement('div');
            row.className = `prob-row ${isTop ? 'top' : ''}`;
            
            const pct = (item.confidence * 100).toFixed(1);
            row.innerHTML = `
                <div class="prob-header">
                    <span>${item.class_name.replace('_', ' ')}</span>
                    <span class="prob-pct">${pct}%</span>
                </div>
                <div class="prob-bar-bg">
                    <div class="prob-bar-fill" style="width: ${pct}%"></div>
                </div>
            `;
            probabilityBars.appendChild(row);
        });
    }

    function showLoading(isLoading) {
        spinner.style.display = isLoading ? 'block' : 'none';
    }

    // Check backend status
    async function checkStatus() {
        try {
            const res = await fetch('/api/status');
            const data = await res.json();
            
            statusPill.className = 'status-pill';
            if (data.model_loaded) {
                statusPill.classList.add('status-ready');
                statusText.textContent = 'YOLOv8 Active (best.pt)';
                pendingBanner.style.display = 'none';
            } else if (data.model_file_exists && !data.yolo_installed) {
                statusPill.classList.add('status-loading');
                statusText.textContent = 'best.pt Found (Install ultralytics)';
                pendingBanner.className = 'banner banner-warning';
                pendingBanner.innerHTML = `
                    <div class="banner-icon">📦</div>
                    <div class="banner-content">
                        <strong>Trained Model Found (best.pt):</strong> Model weights are present! To activate local inference, run:
                        <code>pip install ultralytics</code> or run using <code>run_in_vscode.py</code>.
                    </div>
                `;
                pendingBanner.style.display = 'flex';
            } else {
                statusPill.classList.add('status-warning');
                statusText.textContent = 'Model Pending (Demo Mode)';
                pendingBanner.style.display = 'flex';
            }
        } catch (e) {
            statusPill.className = 'status-pill status-warning';
            statusText.textContent = 'Offline';
        }
    }
});
