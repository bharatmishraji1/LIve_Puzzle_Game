# 🧩 Live Puzzle — OpenCV + MediaPipe

A real-time sliding puzzle game controlled by **pinch gestures**.  
Capture a live webcam frame, shuffle it into tiles, and solve it with your hands.

---

## ✨ Features

| Feature | Details |
|---|---|
| **Live Capture** | Pinch to snapshot the webcam feed as your puzzle image |
| **Pinch Gestures** | Thumb + index finger proximity controls everything |
| **3×3 Sliding Puzzle** | Guaranteed-solvable shuffle via random valid moves |
| **Smooth Animations** | Lerp-based tile transitions, scale-up on drag |
| **Correct-tile Glow** | Green highlight when a tile is in its solved position |
| **Particle Effects** | Burst on tile place + full celebration on solve |
| **FPS Counter** | 30-frame rolling average |
| **Completion Bar** | Live progress percentage |
| **Modern Dark UI** | Glassmorphism-inspired left panel, accent gradients |

---

## 🚀 Installation

### 1. Clone / download the project

```bash
git clone <repo-url>
cd live_puzzle
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Python 3.9 – 3.11** recommended.  
> MediaPipe does not yet support Python 3.12+ on all platforms.

### 4. Run

```bash
python live_puzzle.py
```

---

## 🕹️ Controls

| Action | How |
|---|---|
| **Capture frame** | Pinch (thumb + index) OR press `SPACE` |
| **Pick up a tile** | Pinch over the tile |
| **Move a tile** | Keep pinching, drag to the empty slot |
| **Release tile** | Open your hand |
| **Reshuffle** | Press `R` |
| **New capture** | Press `SPACE` |
| **Quit** | Press `Q` or `ESC` |

---

## 📁 Project Structure

```
live_puzzle/
├── live_puzzle.py      ← main application (all-in-one)
├── requirements.txt
└── README.md
```

---

## ⚡ Optimization Tips

1. **Lighting** — Well-lit hands improve MediaPipe detection accuracy dramatically.
2. **Background** — Plain backgrounds help hand tracking; avoid cluttered scenes.
3. **Camera distance** — Keep hand 40–80 cm from lens for reliable landmark detection.
4. **Resolution** — Change `WINDOW_W / WINDOW_H` for lower-res on older hardware.
5. **Pinch threshold** — Tune `PINCH_THRESHOLD` (default 0.045) if pinch is too sensitive / not sensitive enough.
6. **Grid size** — Change `GRID = 4` for a 4×4 (harder) puzzle.
7. **GPU acceleration** — Install `opencv-contrib-python` and enable CUDA if you have an NVIDIA GPU.
8. **Threading** — For smoother FPS, run webcam capture in a separate thread (see below).

### Thread-safe capture snippet

```python
import threading

class CameraThread:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        self.frame = None
        self.lock = threading.Lock()
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        while True:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.frame = frame

    def read(self):
        with self.lock:
            return self.frame is not None, (self.frame.copy() if self.frame is not None else None)
```

---

## 🐛 Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot open webcam` | Change `cv2.VideoCapture(0)` to `(1)` or `(2)` |
| Hand not detected | Ensure good lighting; keep hand within frame |
| Lag / low FPS | Lower resolution or reduce `max_num_hands` to 1 |
| Pinch not triggering | Adjust `PINCH_THRESHOLD` (try 0.06) |
| Import error for mediapipe | `pip install mediapipe --upgrade` |

---

## 🧠 Architecture Overview

```
run()
 ├── CameraCapture  (cv2.VideoCapture)
 ├── HandTracker    (MediaPipe Hands → pinch detection)
 ├── Puzzle         (grid state + tile slicing + valid-move shuffler)
 ├── ParticleSystem (burst effects + gravity)
 └── UIRenderer     (left panel + board draw + celebrate overlay)
```

---

Made with ❤️ using OpenCV, MediaPipe, and NumPy.
