from pathlib import Path
import json

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"
RESULTS_FILE = ROOT / "results.json"

CLASSES = ["crack", "no_defect", "stringing"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(
    page_title="3D Print Defect Classifier",
    page_icon="🔎",
    layout="wide"
)

# ConvNet V2 architecture must match the Colab training architecture.
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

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
            nn.MaxPool2d(2)
        )
        self.layer1 = ResidualBlock(32, 64, 2)
        self.layer2 = ResidualBlock(64, 128, 2)
        self.layer3 = ResidualBlock(128, 256, 2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.classifier(self.pool(x))


@st.cache_resource
def load_model(model_name):
    if model_name == "ConvNet V2":
        model = ConvNetV2(len(CLASSES))
        checkpoint = MODEL_DIR / "ConvNetV2_best.pth"
    else:
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
        checkpoint = MODEL_DIR / "ResNet50_best.pth"

    if not checkpoint.exists():
        raise FileNotFoundError(
            f"{checkpoint.name} is missing. Put it inside the models folder."
        )

    state = torch.load(checkpoint, map_location=DEVICE)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return model


preprocess = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def read_metrics():
    if not RESULTS_FILE.exists():
        return {}
    try:
        return json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


st.title("3D Printing Defect Classifier")
st.caption("Additive manufacturing image inspection | Crack · No defect · Stringing")

with st.sidebar:
    st.header("Settings")
    selected_model = st.selectbox("AI model", ["ConvNet V2", "ResNet50"])
    st.caption(f"Device: {DEVICE.type.upper()}")
    page = st.radio("Page", ["Classify & count", "Model performance"])

if page == "Classify & count":
    st.subheader("Upload product images")
    st.write("Upload one image or several images. The dashboard will classify each image and count the results.")
    uploads = st.file_uploader(
        "Choose PNG, JPG or JPEG images",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True
    )

    if uploads:
        st.info(f"{len(uploads)} image(s) selected.")
        if st.button("Classify images", type="primary"):
            try:
                model = load_model(selected_model)
                counts = {name: 0 for name in CLASSES}
                records = []
                progress = st.progress(0)

                for index, uploaded in enumerate(uploads):
                    image = Image.open(uploaded).convert("RGB")
                    tensor = preprocess(image).unsqueeze(0).to(DEVICE)

                    with torch.inference_mode():
                        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()

                    pred_index = int(np.argmax(probabilities))
                    predicted = CLASSES[pred_index]
                    confidence = float(probabilities[pred_index]) * 100
                    counts[predicted] += 1

                    records.append({
                        "Image": uploaded.name,
                        "Prediction": predicted.replace("_", " ").title(),
                        "Confidence": f"{confidence:.2f}%"
                    })
                    progress.progress((index + 1) / len(uploads))

                st.success("Classification completed.")

                st.subheader("Image count summary")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total images", len(uploads))
                c2.metric("Crack", counts["crack"])
                c3.metric("Stringing", counts["stringing"])
                c4.metric("No defect", counts["no_defect"])

                st.subheader("Classification results")
                st.dataframe(records, use_container_width=True, hide_index=True)

                st.download_button(
                    "Download results as CSV",
                    data=("Image,Prediction,Confidence\n" + "\n".join(
                        f'"{r["Image"]}","{r["Prediction"]}","{r["Confidence"]}"'
                        for r in records
                    )),
                    file_name="defect_classification_results.csv",
                    mime="text/csv"
                )
                st.caption(
                    "Counts are model predictions for the uploaded batch, not "
                    "verified physical defect counts. Review images before making "
                    "quality-control decisions."
                )

            except Exception as error:
                st.error(str(error))
    else:
        st.info("Upload images to begin. You can select multiple images at once.")

else:
    st.subheader("Model performance")
    st.caption("Metrics are read from results.json. Enter only verified test-set results.")
    metrics = read_metrics()
    for metric, label in [
        ("accuracy", "Accuracy"),
        ("precision", "Macro precision"),
        ("recall", "Macro recall"),
        ("f1_score", "Macro F1-score")
    ]:
        st.markdown(f"**{label}**")
        a, b = st.columns(2)
        for col, name in [(a, "ConvNet V2"), (b, "ResNet50")]:
            value = metrics.get(name, {}).get(metric)
            col.metric(name, "Not entered" if value is None else f"{value:.2f}%")

    st.info("The dashboard does not alter or artificially adjust model performance.")
