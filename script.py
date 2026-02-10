import torch
import torchvision.transforms as transforms
import torchvision.models as models
import cv2
import os
import shutil
import numpy as np

# -------------------------------
# FOLDERS
# -------------------------------
input_folder = "Rabbits"          # your folder with 153 images
moving_folder = "Moving"         # output folder 1
static_folder = "Static"         # output folder 2

os.makedirs(moving_folder, exist_ok=True)
os.makedirs(static_folder, exist_ok=True)

# -------------------------------
# LOAD MODEL (ResNet50)
# -------------------------------
model = models.resnet50(pretrained=True)
model.eval()

# Image preprocessing
preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225]
    )
])

def get_embedding(img):
    img = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        vec = model(img).numpy().flatten()
    return vec

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# -------------------------------
# LOAD REFERENCE IMAGES
# -------------------------------
moving_ref = cv2.imread("moving.jpg")
static_ref = cv2.imread("static.jpg")

moving_emb = get_embedding(moving_ref)
static_emb = get_embedding(static_ref)

# -------------------------------
# PROCESS ALL IMAGES
# -------------------------------
for file in os.listdir(input_folder):
    path = os.path.join(input_folder, file)

    if not file.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    img = cv2.imread(path)
    img_emb = get_embedding(img)

    # similarity score
    sim_moving = cosine_similarity(img_emb, moving_emb)
    sim_static = cosine_similarity(img_emb, static_emb)

    if sim_moving > sim_static:
        shutil.copy(path, moving_folder)
        print(f"{file} → MOVING")
    else:
        shutil.copy(path, static_folder)
        print(f"{file} → STATIC")

print("\n✔ Separation Complete!")
