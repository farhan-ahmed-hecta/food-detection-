# 🍔 FoodLens AI - YOLOv8 Food Classification & Detection

Is project mein 6 food classes (`french_fries`, `hamburger`, `ice_cream`, `omelette`, `pizza`, `sushi`) ke liye YOLOv8 model training, Google Colab setup, aur ek interactive web frontend shamil hai.

---

## 📊 1. Dataset Status

Dataset balanced aur organized hai:
- **`data set/train/`**: 240 images per class (Total: 1,440 images)
- **`data set/test/`**: 60 images per class (Total: 360 images)
- **Grand Total**: 1,800 images (6 classes)
- **Ready-to-upload Zip**: `food_dataset.zip` (101 MB) Colab ke liye tayyar hai.

---

## 🚀 2. Google Colab Par Train Karne Ka Tareeqa

1. [Google Colab](https://colab.research.google.com) open karein.
2. `food_detection_yolov8.ipynb` upload karein.
3. Menu se: **Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU** select karein.
4. Left side panel par Files icon se **`food_dataset.zip`** upload karein.
5. **Runtime $\rightarrow$ Run all** par click karein.
6. Training 4-6 minutes mein mukammal ho jaye gi aur notebook ke aakhri step se **`best.pt`** download ho jaye ga.
7. Downlaod shuda **`best.pt`** ko is project folder mein copy kar dein.

---

## 💻 3. Localhost Web App Chalane Ka Tareeqa

### Option A: Visual Studio / VS Code (F5 Run)
1. **VS Code ya Visual Studio** mein yeh folder (`food detection`) open karein.
2. File explorer se **`run_in_vscode.py`** open karein.
3. Keyboard se **`F5`** dabayein ya top-right par **Play (▶ Run)** button par click karein.
4. Yeh automatically packages check karega aur browser mein `http://localhost:5000` open kar dega!

### Option B: Windows Explorer 1-Click Launch
- Folder mein mojood **`run_app.bat`** par double-click karein.

---

## 📁 4. Project Files Structure

- **`food_detection_yolov8.ipynb`**: Google Colab training notebook with GPU support.
- **`food_dataset.zip`**: Ready-to-upload Colab dataset zip (101 MB).
- **`run_in_vscode.py`**: Visual Studio / VS Code dedicated runner (with auto browser opener).
- **`run_app.bat`**: Windows File Explorer 1-click batch launcher.
- **`app.py`**: Localhost web application server & Green Border vision pipeline.
- **`templates/index.html`**: Modern dark glassmorphism web user interface.
- **`static/css/style.css`**: Styling & Green Border detection theme.
- **`static/js/main.js`**: Drag & drop, live webcam, and prediction handler.
- **`data set/`**: 6 classes dataset (train: 1440, test: 360).
- **`requirements.txt`**: Python dependencies list.
- **`.vscode/launch.json`**: Visual Studio / VS Code F5 Run & Debug configuration.
