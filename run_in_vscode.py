#!/usr/bin/env python3
"""
FoodLens AI - Dedicated Launcher for Visual Studio & VS Code
============================================================
Open this file in Visual Studio or VS Code and click the Run (▶) button
or press F5 to launch the application and open your browser automatically.
"""

import os
import sys
import subprocess
import threading
import time
import webbrowser

def install_missing_dependencies():
    """Auto-installs required packages if they are not yet installed."""
    required = ["ultralytics", "torch", "cv2", "PIL"]
    package_names = {
        "ultralytics": "ultralytics",
        "torch": "torch",
        "cv2": "opencv-python",
        "PIL": "pillow"
    }
    
    missing = []
    for mod in required:
        try:
            __import__(mod)
        except ImportError:
            missing.append(package_names[mod])

    if missing:
        print("=" * 60)
        print("  📦 First-time Setup: Installing required packages...")
        print(f"  Missing: {', '.join(missing)}")
        print("  Please wait a moment while pip installs them...")
        print("=" * 60)
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
            print("  ✅ All packages installed successfully!\n")
        except Exception as e:
            print(f"  [Notice] Could not auto-install: {e}")
            print(f"  You can install manually in terminal: pip install {' '.join(missing)}\n")

def open_browser(url, delay=1.2):
    """Opens the user's default browser once the server is starting."""
    def _open():
        time.sleep(delay)
        print(f"  🌐 Opening Web Browser at: {url}")
        try:
            webbrowser.open(url)
        except Exception:
            pass
    t = threading.Thread(target=_open, daemon=True)
    t.start()

def main():
    print("=" * 60)
    print("   🍔 FoodLens AI - YOLOv8 Food Classification & Detection")
    print("   Running in Visual Studio / VS Code")
    print("=" * 60)

    # 1. Check dependencies
    install_missing_dependencies()

    # 2. Check model file
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "best.pt")
    if os.path.exists(model_path):
        print(f"  ✅ Trained Model Detected: best.pt ({os.path.getsize(model_path) / (1024*1024):.2f} MB)")
    else:
        print("  ℹ️ Notice: best.pt not found yet. Running in interactive demo mode.")

    # 3. Import app backend
    import app

    port = 5000
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            pass

    # 4. Open browser automatically
    open_browser(f"http://localhost:{port}")

    # 5. Start web server
    app.run(port=port)

if __name__ == "__main__":
    main()
