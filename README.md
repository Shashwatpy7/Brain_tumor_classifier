# Brain Tumor MRI Classifier 🧠

A Deep Learning Major Project built with **TensorFlow 2.21.0** and **EfficientNetV2B0** to classify brain tumor MRI slices across 44 distinct pathological classes.

## 🚀 Live Demo
Our web app is deployed and fully interactive on Hugging Face Spaces!
👉 **[https://shashwatpie-brainmri.hf.space/?__theme=system&deep_link=7uCOs2urHbw]**

## 📊 Project Highlights
* **Architecture:** EfficientNetV2B0 (Transfer Learning)
* **Performance:** **67.49% Top-1 Validation Accuracy** across 44 highly granular categories.
* **Imbalance Resolution:** Handled severe data imbalance using strategic **Class Weights** and customized **Data Augmentation**.
* **Interface:** Gradio-powered cloud web app featuring a **Top-3 Diagnostic Prediction Matrix** for medical decision support.

## 📂 Project Structure
* `train.py` - Core training pipeline with augmentation and class weights.
* `check_results.py` - Script to generate the text classification report and confusion matrix.
* `chatbot.py` - Local desktop Tkinter GUI application.
* `app.py` - Production Gradio script running on Hugging Face.