import os
import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image

# 1. Load Model and Set up Classes
MODEL_PATH = "best_mri_classifier.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Explicitly list your 44 classes in exact alphabetical order
CLASS_NAMES = [
    'Astrocitoma T1', 'Astrocitoma T1C+', 'Astrocitoma T2', 'Carcinoma T1',
    'Carcinoma T1C+', 'Carcinoma T2', 'Ependimoma T1', 'Ependimoma T1C+',
    'Ependimoma T2', 'Ganglioglioma T1', 'Ganglioglioma T1C+', 'Ganglioglioma T2',
    'Germinoma T1', 'Germinoma T1C+', 'Germinoma T2', 'Glioblastoma T1',
    'Glioblastoma T1C+', 'Glioblastoma T2', 'Granuloma T1', 'Granuloma T1C+',
    'Granuloma T2', 'Meduloblastoma T1', 'Meduloblastoma T1C+', 'Meduloblastoma T2',
    'Meningioma T1', 'Meningioma T1C+', 'Meningioma T2', 'Neurocitoma T1',
    'Neurocitoma T1C+', 'Neurocitoma T2', 'Oligodendroglioma T1', 'Oligodendroglioma T1C+',
    'Oligodendroglioma T2', 'Papiloma T1', 'Papiloma T1C+', 'Papiloma T2',
    'Schwannoma T1', 'Schwannoma T1C+', 'Schwannoma T2', 'Tuberculoma T1',
    'Tuberculoma T1C+', 'Tuberculoma T2', '_NORMAL T1', '_NORMAL T2'
]

# 2. Prediction Function for Web
def predict_mri(input_image):
    if input_image is None:
        return "Please upload an image."
    
    # Preprocess (Convert PIL image to numpy array)
    img = input_image.resize((224, 224))
    img_array = np.array(img)
    
    # Ensure 3 channels (RGB)
    if len(img_array.shape) == 2:  # Grayscale check
        img_array = np.stack((img_array,)*3, axis=-1)
    elif img_array.shape[2] == 4:  # RGBA check
        img_array = img_array[:,:,:3]
        
    img_preprocessed = tf.keras.applications.efficientnet_v2.preprocess_input(img_array.astype(np.float32))
    img_expanded = np.expand_dims(img_preprocessed, axis=0)
    
    # Predict
    preds = model.predict(img_expanded)[0]
    
    # Format as a dictionary of {ClassName: Probability} for Gradio's Label component
    return {CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))}

# 3. Build the Web Interface
demo = gr.Interface(
    fn=predict_mri,
    inputs=gr.Image(type="pil", label="Upload Brain MRI Scan"),
    outputs=gr.Label(num_top_classes=3, label="Top 3 Diagnostic Predictions"),
    title="Brain Tumor MRI Classifier",
    description="Major Project Presentation Demo: Upload an MRI slice to view the deep learning multi-class prediction matrix.",
    theme="soft"
)

if __name__ == "__main__":
    demo.launch()