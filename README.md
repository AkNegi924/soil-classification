# Soil Classification with LIME

An explainable deep learning pipeline to classify soil images into 7 geological types. Built with TensorFlow (EfficientNetB0) and Gradio, using LIME (Local Interpretable Model-agnostic Explanations) to highlight the key visual features behind each prediction.

<img width="1280" height="894" alt="ui" src="https://github.com/user-attachments/assets/28791ea1-7f38-4d06-a744-effe0095c91c" />


## 🌱 Classified Soil Types
- Alluvial Soil
- Arid Soil
- Black Soil
- Laterite Soil
- Mountain Soil
- Red Soil
- Yellow Soil

## 📊 Dataset
Trained on the [Comprehensive Soil Classification Datasets](https://www.kaggle.com/datasets/ai4a-lab/comprehensive-soil-classification-datasets) on Kaggle.

## 🚀 Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Gradio web application:**
   ```bash
   python app.py
   ```
   *(By default, this will load `best_efficientnetb0.keras` and `metadata.pkl` from the root directory)*
