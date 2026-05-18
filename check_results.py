import tensorflow as tf
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

# 1. Constants (Must match train.py)
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
DATA_DIR = 'data/'

# 2. Load the modern Dataset (Validation subset)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False # Very important for Confusion Matrix!
)

CLASS_NAMES = val_ds.class_names

# 3. Load and Compile Model
model = tf.keras.models.load_model('best_mri_classifier.h5')

print("Evaluating on the 20% validation data...")

# 4. Get True Labels and Predictions
y_true = np.concatenate([y for x, y in val_ds], axis=0)
y_pred_probs = model.predict(val_ds)
y_pred = np.argmax(y_pred_probs, axis=1)

# 5. Print the Text Report
print("\n================ CLASSIFICATION REPORT ================")
print(classification_report(
    y_true, 
    y_pred, 
    labels=np.arange(len(CLASS_NAMES)), # Maps 0 to 43 explicitly
    target_names=CLASS_NAMES
))
print("=======================================================\n")

# 6. Plot Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(18, 14))
sns.heatmap(cm, annot=False, cmap='Blues', 
            xticklabels=CLASS_NAMES, 
            yticklabels=CLASS_NAMES)
plt.title('Brain Tumor Classification: Validation Set Performance')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()