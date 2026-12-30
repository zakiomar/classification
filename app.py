from pathlib import Path
import io
import csv
import json

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

CLASSES = ["crack", "no_defect", "stringing"]
ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "ConvNetV2_best.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(page_title="3D Print Defect Classifier", page_icon="🔎", layout="wide")

# This architecture must match the architecture used when the checkpoint was trained.
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if stride != 1 or in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x):
        identity = self.shortcut(x)
        x = self.act(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.act(x + identity)


class ConvNetV2(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.layer1 = ResidualBlock(32, 64, 2)
        self.layer2 = ResidualBlock(64, 128, 2)
        self.layer3 = ResidualBlock(128, 256, 2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, num_classes))

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.classifier(self.pool(x))


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Upload ConvNetV2_best.pth into the GitHub models/ folder."
        )
    model = ConvNetV2(num_classes=3)
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model


preprocess = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def predict(image, model):
    image = image.convert("RGB")
    tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    index = int(np.argmax(probs))
    return CLASSES[index], float(probs[index] * 100)


def show_prediction(image, model):
    label, confidence = predict(image, model)
    st.image(image, caption="Input image", use_container_width=True)
    st.success(f"Prediction: {label.replace('_', ' ').title()}")
    st.metric("Confidence", f"{confidence:.2f}%")


st.title("3D Printing Defect Classifier")
st.write("Choose an image source to inspect your 3D-printed product.")

upload_tab, camera_tab = st.tabs(["📁 Upload from Computer", "📷 Live Camera"])

try:
    model = load_model()
except Exception as e:
    model = None
    st.error(f"Unable to load ConvNet V2: {e}")

with upload_tab:
    st.subheader("Upload images from your computer")
    files = st.file_uploader(
        "Choose PNG, JPG or JPEG images",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )
    if files and st.button("Classify uploaded images", type="primary"):
        if model is None:
            st.error("The model is not loaded. Check the model file.")
        else:
            counts = {name: 0 for name in CLASSES}
            rows = []
            for file in files:
                image = Image.open(file).convert("RGB")
                label, confidence = predict(image, model)
                counts[label] += 1
                rows.append({
                    "Image": file.name,
                    "Prediction": label.replace("_", " ").title(),
                    "Confidence": f"{confidence:.2f}%",
                })

            st.subheader("Image count")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total images", len(files))
            c2.metric("Crack", counts["crack"])
            c3.metric("Stringing", counts["stringing"])
            c4.metric("No defect", counts["no_defect"])
            st.dataframe(rows, use_container_width=True, hide_index=True)

            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=["Image", "Prediction", "Confidence"])
            writer.writeheader()
            writer.writerows(rows)
            st.download_button(
                "Download CSV results",
                buffer.getvalue(),
                "defect_results.csv",
                "text/csv",
            )
            st.caption("Counts represent images classified into each category, not individual defect instances.")

with camera_tab:
    st.subheader("Capture using your webcam")
    st.write("Allow camera access when your browser asks. Position the product and take a photo.")
    photo = st.camera_input("Take a picture")
    if photo is not None:
        if model is None:
            st.error("The model is not loaded. Check the model file.")
        elif st.button("Classify captured photo", type="primary"):
            image = Image.open(photo).convert("RGB")
            show_prediction(image, model)

st.caption("Camera mode captures a still photo for classification; it does not continuously analyse live video.")
