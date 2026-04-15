# 🧠 HyCoViT Medical AI (NeuroVision+)
Advanced Medical Imaging AI for Brain MRI Analysis using Deep Learning and Explainable AI (Grad-CAM).

## 🚀 Overview
HyCoViT (Hybrid Convolutional Vision Transformer) is a deep learning-based system that analyzes Brain MRI images to detect Glioma, Meningioma, Pituitary Tumor, and No Tumor. It provides real-time predictions, Grad-CAM heatmaps, confidence scores, and a web-based interface.

## 🧠 Features
- Multi-class Brain Tumor Classification
- Real-time inference (<2 sec)
- Grad-CAM visualization (Explainable AI)
- Confidence distribution per class
- Clinical insights and recommendations

## 💻 Tech Stack
- Backend: Flask (Python)
- Frontend: HTML, CSS, JavaScript
- Deep Learning: PyTorch
- Image Processing: OpenCV, PIL

## 🏗️ Architecture
Frontend (HTML/CSS/JS) → Flask API → HyCoViT Model (PyTorch CNN) → Grad-CAM Visualization

## 📁 Project Structure
hycovit/
├── app.py
├── index.html
├── script.js
├── style.css
├── requirements.txt
├── README.md
├── hycovit_final_best.pth
└── test_images/

## ⚙️ Installation
Clone the repository:
git clone https://github.com/yourusername/hycovit.git
cd hycovit

Create virtual environment:
python -m venv venv
source venv/bin/activate   (Linux/Mac)
venv\Scripts\activate      (Windows)

Install dependencies:
pip install -r requirements.txt

Add model weights:
Place hycovit_final_best.pth in root directory.

## ▶️ Run the Project
python app.py
Server runs at: http://localhost:5000

## 📡 API Endpoints
POST /api/analyze → Upload MRI image for prediction
GET /api/system/status → Check system status

Example Response:
{
  "condition": "Glioma",
  "confidence": 0.94,
  "severity": "High"
}

## 🔍 Model Details
- Architecture: Custom CNN (HyCoViT-inspired)
- Input Size: 224 × 224
- Output Classes: 4
- Activation: Mish
- Visualization: Grad-CAM

## ⚠️ Disclaimer
This project is for research and educational purposes only. It is not intended for clinical diagnosis or medical decision-making. Always consult qualified healthcare professionals.


## ⭐ Support
If you find this project useful, consider giving it a ⭐ on GitHub.
