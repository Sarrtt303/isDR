import os
import pickle
import numpy as np
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications.resnet50 import preprocess_input

# =============================
# 1. Load Hugging Face dataset
# =============================
dataset = load_dataset("clip-benchmark/wds_vtab-diabetic_retinopathy", split="train")

print("Total samples:", len(dataset))

# =============================
# 2. Convert dataset to arrays
# =============================
images = []
labels = []

for sample in dataset:
    img = sample["image"].convert("L")  # grayscale
    img = img.resize((228, 228))        # resize (match your ResNet input later)
    img = np.array(img, dtype=np.uint8)

    images.append(img)
    labels.append(sample["label"])

images = np.array(images)
labels = np.array(labels)

print("Image array shape:", images.shape)
print("Labels array shape:", labels.shape)

# =============================
# 3. Train/Val/Test split
# =============================
X_train, X_temp, y_train, y_temp = train_test_split(images, labels, test_size=0.3, stratify=labels, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

print("Train:", X_train.shape, y_train.shape)
print("Val:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)

# =============================
# 4. Save as Pickle files
# =============================
output_dir = "dr_pickles"
os.makedirs(output_dir, exist_ok=True)

with open(os.path.join(output_dir, "clahe_only_train_data.pkl"), "wb") as f:
    pickle.dump((X_train, y_train), f)

with open(os.path.join(output_dir, "clahe_only_val_data.pkl"), "wb") as f:
    pickle.dump((X_val, y_val), f)

with open(os.path.join(output_dir, "clahe_only_test_data.pkl"), "wb") as f:
    pickle.dump((X_test, y_test), f)

print("✅ Saved pickle files in", output_dir)
