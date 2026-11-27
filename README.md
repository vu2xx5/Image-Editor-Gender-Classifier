# Image Editor & Face Gender Classifier

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-image](https://img.shields.io/badge/scikit--image-HOG%20Features-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-image.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Logistic%20Regression-013243?logo=numpy&logoColor=white)](https://numpy.org/)

An interactive web application built with **Streamlit** and **OpenCV** that combines essential **image editing tools** with a lightweight **Face Gender Classification** pipeline powered by **HOG (Histogram of Oriented Gradients)** feature extraction and a **Logistic Regression** classifier implemented from scratch in NumPy.

---

## Key Features

### 1. Flexible Image Input
- **Sample Gallery (`db/`):** Quickly test the workflow using built-in sample images from the sidebar selector.
- **Custom Upload:** Upload any local `JPG`, `JPEG`, or `PNG` image directly from the browser.

### 2. Interactive Image Editing (`edit_picture/edit.py`)
- **Brightness Adjustment:** Dynamically scale pixel intensity from `0.5×` to `3.0×` using `cv2.convertScaleAbs` and export the result as PNG.
- **Image Rotation:** Rotate images in `90°` increments (`0°`, `90°`, `180°`, `270°`) with instant preview and PNG download.
- **Gaussian Blur:** Apply configurable Gaussian smoothing with odd kernel sizes from `3×3` up to `11×11` and export as PNG.
- **Interactive Region Cropping:** Draw a bounding box directly on the image using `streamlit-drawable-canvas` (auto-scaled to a `700 px` max canvas width and mapped accurately back to native image coordinates), preview the cropped region, and download it as JPEG.

### 3. Face Gender Classification (`model/HOG.py` & `model/logistic.py`)
- **One-Click Inference on Cropped Faces:** Crop any face region in the canvas and click **"Dự đoán ảnh đã cắt"** to predict gender (**Male / Female**) along with calibrated class probabilities (`% Nam` / `% Nữ`).
- **Lightweight Pure-NumPy Inference:** Loads pre-trained Logistic Regression weights (`weights/weights.txt` & `weights/bias.txt`) with zero deep-learning framework overhead.

---

## System Architecture

```mermaid
flowchart LR
    A["Input Image (Upload or db/ Gallery)"] --> B{"Select Operation"}
    B -->|Edit| C["Brightness / Rotate / Gaussian Blur (OpenCV)"]
    C --> D["Preview & Download PNG"]
    B -->|Crop & Classify| E["Interactive Canvas Crop (streamlit-drawable-canvas)"]
    E --> F["Save Cropped Face (db/output.jpg)"]
    F --> G["Preprocess (Grayscale + Resize 128x128)"]
    G --> H["HOG Feature Extractor (8,100-dim L2-Hys)"]
    H --> I["Logistic Regression Sigmoid (weights.txt + bias.txt)"]
    I --> J["Gender Prediction & Male/Female Probabilities"]
```

### Model & Feature Extraction Details

| Component | Configuration / Specification |
| :--- | :--- |
| **Input Preprocessing** | BGR → Grayscale (`cv2.cvtColor`), resized to `128 × 128` px |
| **Feature Extractor** | `skimage.feature.hog` — `orientations=9`, `pixels_per_cell=(8, 8)`, `cells_per_block=(2, 2)`, `block_norm="L2-Hys"` |
| **Feature Vector Dimension** | `15 × 15 × (2 × 2) × 9 = 8,100` features |
| **Classifier** | Binary Logistic Regression: $P(\text{Female} \mid x) = \sigma(w^\top x + b) = \frac{1}{1 + e^{-(w^\top x + b)}}$ |
| **Decision Threshold** | `probability >= 0.5` → Female (`1` / *Nữ*), otherwise Male (`0` / *Nam*) |
| **Pre-trained Artifacts** | `weights/weights.txt` (8,100 weights), `weights/bias.txt` (scalar bias) |

---

## Dataset Overview (`archive/`)

The repository includes a labeled facial gender dataset organized into training and validation splits:

| Split | Female (`1`) | Male (`0`) | Total Images |
| :--- | ---: | ---: | ---: |
| `archive/Training/` | 23,243 | 23,766 | **47,009** |
| `archive/Validation/` | 5,841 | 5,808 | **11,649** |
| **Total** | **29,084** | **29,574** | **58,658** |

---

## Project Structure

```text
Image-Editor-Gender-Classifier/
├── app.py                     # Main Streamlit UI, image editing & gender prediction workflow
├── edit_picture/
│   └── edit.py                # Edit class: rotation, brightness scaling, Gaussian blur
├── model/
│   ├── HOG.py                 # GenderClassifier: grayscale/resize preprocessing & HOG extraction
│   └── logistic.py            # PredictModel: weight loader & NumPy sigmoid classifier
├── utils/
│   └── image_files.py         # Upload decoder (OpenCV) & responsive canvas size calculator
├── weights/
│   ├── weights.txt            # Pre-trained 8,100-dimensional Logistic Regression weight vector
│   └── bias.txt               # Pre-trained Logistic Regression scalar bias
├── db/                        # Built-in sample images & temporary cropped output (output.jpg)
└── archive/
    ├── Training/              # Training face images (female/, male/)
    └── Validation/            # Validation face images (female/, male/)
```

---

## Getting Started

### Prerequisites
- Python **3.9+**
- `pip`

### 1. Clone the Repository
```bash
git clone https://github.com/vu2xx5/Image-Editor-Gender-Classifier.git
cd Image-Editor-Gender-Classifier
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

pip install streamlit streamlit-drawable-canvas opencv-python pillow numpy scikit-image
```

### 3. Run the Application
```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`.

> **Note for Linux (case-sensitive filesystems):** Line 9 of `app.py` imports `from model.Logistic import *`, while the module filename is `model/logistic.py`. On Linux, update that import to `from model.logistic import *` before running.

---

## Usage Walkthrough

1. **Choose an Image:** Select a sample photo from the **Ảnh gợi ý** dropdown in the sidebar, or leave it unselected and upload your own image via **Tải ảnh lên**.
2. **Edit Image:** Pick **Chỉnh sửa độ sáng**, **Xoay ảnh**, or **Làm mờ**, adjust the slider, and click **Tải ảnh** to save the edited image.
3. **Crop & Predict Gender:**
   - Select **Cắt ảnh**.
   - Click and drag a rectangle around a face on the interactive canvas.
   - Review the cropped face preview and click **Dự đoán ảnh đã cắt** to view the predicted gender and confidence percentages.

---

## Tech Stack

- **Frontend / UI:** [Streamlit](https://streamlit.io/), [streamlit-drawable-canvas](https://github.com/andfanilo/streamlit-drawable-canvas)
- **Image Processing:** [OpenCV](https://opencv.org/), [Pillow (PIL)](https://python-pillow.org/)
- **Feature Extraction & ML:** [scikit-image (HOG)](https://scikit-image.org/), [NumPy](https://numpy.org/)

---

## Author

**Tran Quang Vu** — [@vu2xx5](https://github.com/vu2xx5)
