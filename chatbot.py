import os
import numpy as np
import cv2
import tensorflow as tf
import warnings
from tkinter import Tk, Label, Button, filedialog, messagebox
from PIL import Image, ImageTk

warnings.filterwarnings("ignore")

# ------------------ CONSTANTS ------------------
MODEL_PATH = "best_mri_classifier.h5"
DATA_DIR = "data/"

# ------------------ LOAD MODEL ------------------
model = tf.keras.models.load_model(MODEL_PATH)
temp_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    image_size=(224, 224),
    batch_size=1
)
CLASS_NAMES = temp_ds.class_names
print(f"Loaded {len(CLASS_NAMES)} classes: {CLASS_NAMES}")

# ------------------ IMAGE PREPROCESS ------------------
def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Image not found or invalid path.")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = tf.keras.applications.efficientnet_v2.preprocess_input(img.astype(np.float32))
    img = np.expand_dims(img, axis=0)
    return img

# ------------------ PREDICTION FUNCTION ------------------
def predict_image(image_path):
    try:
        # Preprocess using the same logic as training
        img = preprocess_image(image_path)
        preds = model.predict(img)[0]
        
        # Get Top 3 using numpy argsort (descending)
        top_indices = np.argsort(preds)[-3:][::-1]
        
        results = []
        for i in top_indices:
            results.append({
                "class": CLASS_NAMES[i],
                "confidence": preds[i] * 100
            })
        return results
    except Exception as e:
        messagebox.showerror("Error", f"Prediction Failed: {str(e)}")
        return None

# ------------------ GUI CALLBACKS ------------------
def browse_image():
    file_path = filedialog.askopenfilename(
        title="Select MRI Image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png")]
    )
    if file_path:
        # Display the image
        img_display = Image.open(file_path).resize((250, 250))
        photo = ImageTk.PhotoImage(img_display)
        image_label.config(image=photo)
        image_label.image = photo

        # Get Top 3 Predictions
        top_results = predict_image(file_path)
        
        if top_results:
            # Format the display text
            display_text = "Top Predictions:\n\n"
            for i, res in enumerate(top_results):
                display_text += f"{i+1}. {res['class']}\n({res['confidence']:.2f}%)\n\n"
            
            # Change color based on top confidence
            top_conf = top_results[0]['confidence']
            text_color = "green" if top_conf > 70 else "orange" if top_conf > 40 else "red"
            
            result_label.config(text=display_text, fg=text_color)

# ------------------ GUI SETUP (Small change for multi-line) ------------------
root = Tk()
root.title("Brain Tumor MRI Diagnostic Tool")
root.geometry("450x650") # Made it slightly taller for the list

Label(root, text="AI Diagnostic Assistant", font=("Arial", 16, "bold")).pack(pady=10)

image_label = Label(root, bg="gray") # Added background for empty state
image_label.pack(pady=10)

browse_btn = Button(root, text="Upload Scan", font=("Arial", 12), command=browse_image)
browse_btn.pack(pady=10)

# Label updated for better multi-line look
result_label = Label(root, text="Results will appear here", font=("Arial", 12), justify="center")
result_label.pack(pady=10)

root.mainloop()