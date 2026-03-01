# 🎥 Advanced Motion & Human Detection App

A high-performance, real-time surveillance tool built with Python and OpenCV. Features human body detection (HOG) and adaptive motion tracking.

## 📋 Prerequisites
- Python 3.8 or higher
- A working webcam/camera

---

## 🐧 Linux Installation & Run

1. **Open your terminal** and navigate to the project folder.
2. **Create a virtual environment**:
   ```bash
   python3 -m venv venv
   ```
3. **Activate the environment**:
   ```bash
   source venv/bin/activate
   ```
4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
5. **Run the application**:
   ```bash
   python motion_detector.py
   ```

---

## 🪟 Windows Installation & Run

1. **Open PowerShell or CMD** and navigate to the project folder.
2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   ```
3. **Activate the environment**:
   - **PowerShell**: `.\venv\Scripts\Activate.ps1`
   - **CMD**: `.\venv\Scripts\activate.bat`
4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
5. **Run the application**:
   ```bash
   python motion_detector.py
   ```

---

## 🛠️ Controls & Features

| Key | Action |
| :--- | :--- |
| **Q** / **ESC** | Quit the application |
| **S** | Save a snapshot to the `snapshots/` folder |
| **R** | Reset the background model (if lighting changes) |

- **Red Boxes**: Detected Humans (Body detection)
- **Yellow Boxes**: General Motion (Movement detection)
- **Status Overlay**: Real-time FPS, timestamp, and detection counts.

## ⚙️ Configuration (Advanced)
You can customize the app using command-line arguments:
```bash
# Example: Higher sensitivity (lower area) and custom camera index
python motion_detector.py --min-area 1500 --source 1
```
Available flags: `--source`, `--min-area`, `--person-mode`, `--snapshot-dir`, `--no-display`.
