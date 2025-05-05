# 🎥 AI-Based Security Surveillance System

An AI-powered video surveillance system that detects and classifies criminal activities from CCTV footage using deep learning. Trained on the UCF Crime Dataset with multi-modal preprocessing — frame extraction, optical flow, and YOLOv8 object detection.

---

## 📌 Project Overview

This project tackles real-world crime detection from surveillance footage using a research-driven approach. Videos are preprocessed into frames, motion patterns are extracted via optical flow, and objects are identified using YOLO — all feeding into state-of-the-art deep learning models for crime classification across 14 categories.

---

## 🗃️ Dataset

**UCF Crime Dataset** — a large-scale benchmark for anomaly detection in surveillance videos.

| Property | Value |
|---|---|
| Total Videos | 1,500+ |
| Crime Categories | 14 (Arson, Assault, Burglary, Explosion, Fighting, etc.) |
| Format | MP4 video files |
| Frame Rate | 30 fps |
| Resolution | 240×320 |

Each video is labeled by crime category, making it suitable for supervised classification.

---

## ⚙️ Preprocessing Pipeline

### 1. Video to Frames Conversion
- Used `cv2.VideoCapture()` to extract frames at every **15th interval** to reduce redundancy
- Enables frame-level feature extraction for image-based deep learning models

### 2. Optical Flow — Motion Analysis
- Applied **Farneback Optical Flow** (`cv2.calcOpticalFlowFarneback`) between consecutive frames
- Generates motion heatmaps highlighting regions of high movement intensity
- Captures sudden movements and irregular behaviors characteristic of criminal activity

### 3. Object Detection — YOLOv8
- Used **YOLOv8 pre-trained model** to detect people, vehicles, and relevant objects per frame
- Bounding box coordinates and class labels used as additional input features
- Flags suspicious entities (e.g., weapons, unusual crowd behavior)

### Preprocessing Visualizations
Three techniques visualized:
- **YOLO** — annotated frames with detected objects
- **Optical Flow** — motion heatmap between consecutive frames
- **Background Subtraction** — foreground activity isolation

---

## 🤖 Models

### EfficientNet-B0
A CNN that scales depth, width, and resolution using a compound coefficient. Used as the baseline model for suspicious activity detection.
- Lightweight architecture with high accuracy and fast convergence

### ResNet-18
An 18-layer residual network with skip connections to prevent vanishing gradients. Used as a reference model for comparison.
- Compact yet powerful, suitable for relatively smaller datasets

### Vision Transformer (ViT)
Transformer-based model using attention mechanisms to capture long-range spatial and temporal dependencies across image patches.
- Integrates multi-modal inputs: raw frames + motion heatmaps + YOLO features
- Designed for enhanced crime classification from frame sequences

---

## 📈 Results

Models trained on UCF Crime Dataset subset — 10 epochs, 80-10-10 train/val/test split.

### EfficientNet-B0

| Epoch | Loss | Train Accuracy | Val Accuracy |
|---|---|---|---|
| 1 | 31.0966 | 80.00% | 96.67% |
| 2 | 4.1240 | 96.71% | 99.33% |
| 10 | 0.1453 | 99.71% | 99.33% |
| **Best** | — | — | **100.00%** (epoch 6) |

### ResNet-18

| Epoch | Loss | Train Accuracy | Val Accuracy |
|---|---|---|---|
| 1 | 11.9867 | 89.71% | 97.33% |
| 2 | 1.2589 | 98.14% | 99.33% |
| 3+ | ~0.006 | 100.00% | **100.00%** |
| **Best** | — | — | **100.00%** (epoch 3+) |

### Vision Transformer (ViT)
Multi-modal training with combined image + motion + object detection inputs — ongoing fine-tuning.

---

## 🚀 Future Work

- **ViT Fine-Tuning:** Finalize training on combined multi-modal inputs
- **2-Stage Pipeline:** Model 1 detects if crime is occurring → Model 2 classifies crime type
- **Real-time Inference:** Optimize for edge device deployment on live camera feeds
- **Crime Localization:** Extend YOLO to highlight crime locations within frames

---

## 🛠️ Tech Stack

- **Language:** Python
- **Video Processing:** OpenCV (frame extraction, optical flow)
- **Object Detection:** YOLOv8 (Ultralytics)
- **Deep Learning:** PyTorch / TensorFlow
- **Models:** EfficientNet-B0, ResNet-18, Vision Transformer (ViT)
- **Deployment:** Streamlit (`app.py`)
- **Environment:** Jupyter Notebook, GPU-accelerated training

---

## 📁 Project Structure

```
ai-security-surveillance/
├── models.ipynb                          # Model training and evaluation notebook
├── 1-eda-report.docx                     # EDA report — dataset analysis & preprocessing
├── 2-final-report.docx                   # Final project report
├── training-files/
│   ├── app.py                            # Streamlit deployment app
│   ├── config.toml                       # App configuration
│   ├── efficientnet-b0_metrics.pkl       # EfficientNet-B0 saved metrics
│   ├── resnet-50_metrics.pkl             # ResNet saved metrics
│   ├── ResNet-50.pkl                     # ResNet trained model
│   ├── Vision Transformer (ViT).pkl      # ViT trained model
│   ├── vision_transformer_(vit)_metrics.pkl  # ViT metrics
│   └── training_plots_vit.png            # Training accuracy/loss plots
└── README.md
```
