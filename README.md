# Knee Osteoarthritis Diagnosis with X-ray Images

This project provides an experimental research and demonstration system for analyzing bilateral knee X-ray images. It combines bone segmentation, Kellgren-Lawrence (KL) grade classification, masked-region reconstruction, residual visualization, and a clinical-style review interface.

The project does not replace professional medical diagnosis, radiological assessment, or consultation with a qualified healthcare provider. Any prediction produced by this system is for research and demonstration purposes only.

![Project demonstration](1217.gif)

## Overview

The inference pipeline accepts a separate left-knee image and right-knee image. For each side, it performs:

1. Bone segmentation for the femur and tibia.
2. KL grade classification from the knee X-ray.
3. Knee-region reconstruction from a masked or damaged image representation.
4. Residual heatmap generation to highlight differences between the original and reconstructed images.
5. ViT Grad-CAM visualization for exploring image regions that influenced the predicted KL grade.
6. Probability and visual-result presentation through Streamlit or FastAPI.

Clinical metadata is accepted by the API as optional contextual information, but it is not currently used as input to any image model.

## KL Grading

The classifier predicts five standard KL categories:

| Grade | Description |
|---|---|
| 0 | No osteoarthritis |
| 1 | Doubtful osteoarthritis |
| 2 | Minimal osteoarthritis |
| 3 | Moderate osteoarthritis |
| 4 | Severe osteoarthritis |

## Tech Stack

- **PyTorch and Torchvision** — train the ViT-B/16 KL-grade classifier and U-Net reconstruction model.
- **Ultralytics YOLO11** — segment the femur and tibia to locate the knee region.
- **OpenCV and Pillow** — process X-ray images and generate visualizations.
- **FastAPI and Streamlit** — provide prediction API and interactive demo interfaces.
- **ONNX Runtime** — optionally run exported models for inference.


## Setup

### Requirements

- Windows 10 or later
- Python 3.10 or later
- CUDA-compatible GPU is recommended for training
- CPU inference is supported
- Git

### Installation

From a PowerShell terminal in the project root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell script execution is disabled, activate the environment with:

```powershell
.venv\Scripts\activate.bat
```

## Running the Applications

### Streamlit Interface

```powershell
cd src
streamlit run streamlit_app.py
```
Open the local URL printed by Streamlit.
To view the optional Grad-CAM overlay, select **Generate Grad-CAM** before clicking **Analyze both knees**; then choose **Grad-CAM** in the view selector.

## Limitations

- The system has not been clinically validated for diagnostic use.
- KL grades can be ambiguous and require expert radiological interpretation.
- Model performance depends on image quality, positioning, acquisition equipment, and dataset representativeness.
- Predictions may contain errors or biases.
- Residual heatmaps are explanatory visualizations, not standalone pathology detectors.
- Grad-CAM is an experimental visualization, not a validated explanation of model decisions or a pathology detector.
- Clinical fields are not currently used by the image models.

## License

MIT License

Copyright (c) 2026

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
