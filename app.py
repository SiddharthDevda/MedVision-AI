import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import json
import os

# Page configuration
st.set_page_config(
    page_title="MedVision AI",
    page_icon="🩻",
    layout="centered"
)

st.title("🩻 MedVision AI")
st.write("AI-powered Chest X-ray Research Assistant")

# Paths
MODEL_PATH = "models/densenet121_medvision_v2_best.pth"
THRESHOLD_PATH = "artifacts/optimized_thresholds.json"

TARGETS = ["Atelectasis", "Cardiomegaly", "Effusion"]

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
@st.cache_resource
def load_model():
    model = models.densenet121(weights=None)
    model.classifier = nn.Linear(
        model.classifier.in_features,
        len(TARGETS)
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model

# Load thresholds
@st.cache_data
def load_thresholds():
    with open(THRESHOLD_PATH, "r") as file:
        return json.load(file)

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Upload image
uploaded_file = st.file_uploader(
    "Upload a Chest X-ray image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Chest X-ray", width=350)

    if st.button("Analyze X-ray"):

        try:
            model = load_model()
            thresholds = load_thresholds()

            image_tensor = transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(image_tensor)
                probabilities = torch.sigmoid(outputs)[0].cpu().numpy()

            st.subheader("Prediction Results")

            for disease, probability in zip(TARGETS, probabilities):

                threshold = float(thresholds[disease])
                prediction = probability >= threshold

                st.write(f"**{disease}**")
                st.progress(float(probability))
                st.write(f"Probability: {probability * 100:.2f}%")

                if prediction:
                    st.warning("Model flagged this finding")
                else:
                    st.success("Model did not flag this finding")

                st.write("---")

        except Exception as error:
            st.error(f"Error: {error}")

st.caption(
    "Research prototype only. Not intended for medical diagnosis."
)