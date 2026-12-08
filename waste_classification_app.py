import os

import streamlit as st
import torch
import torch.nn as nn
import pandas as pd
from torchvision import models, transforms
from PIL import Image


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="EcoVision | Waste AI",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# CUSTOM STYLING
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #f4faf6 0%, #edf7f0 55%, #f8fbf8 100%);
        color: #173b2b;
    }

    [data-testid="stHeader"] {
        background: rgba(244, 250, 246, 0.85);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #123d2b 0%, #0b2d20 100%);
    }

    [data-testid="stSidebar"] * {
        color: #f1fff5 !important;
    }

    .hero {
        padding: 2.1rem 2.2rem;
        border-radius: 26px;
        color: white;
        background: linear-gradient(115deg, #0d3b29 0%, #147447 58%, #39a96b 100%);
        box-shadow: 0 14px 35px rgba(17, 91, 57, 0.16);
        margin-bottom: 1.4rem;
    }

    .hero-tag {
        display: inline-block;
        padding: 6px 12px;
        border: 1px solid rgba(255,255,255,.35);
        border-radius: 999px;
        background: rgba(255,255,255,.12);
        font-size: 0.78rem;
        letter-spacing: .06em;
        text-transform: uppercase;
        margin-bottom: 12px;
    }

    .hero h1 {
        color: white;
        font-size: clamp(2rem, 4vw, 3.1rem);
        line-height: 1.1;
        margin: 0 0 10px 0;
        font-weight: 800;
    }

    .hero p {
        color: #e3f7e9;
        font-size: 1.03rem;
        max-width: 720px;
        margin: 0;
    }

    .section-title {
        color: #16452f;
        font-size: 1.2rem;
        font-weight: 800;
        margin: .5rem 0 .25rem 0;
    }

    .section-subtitle {
        color: #648071;
        font-size: .92rem;
        margin-bottom: 1rem;
    }

    .info-card {
        background: rgba(255,255,255,.88);
        border: 1px solid #dcebe0;
        border-radius: 18px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 5px 18px rgba(20, 70, 45, .045);
        min-height: 112px;
    }

    .info-card .card-icon {
        font-size: 1.45rem;
        margin-bottom: 5px;
    }

    .info-card .card-title {
        color: #174b32;
        font-weight: 800;
        font-size: .98rem;
        margin-bottom: 3px;
    }

    .info-card .card-copy {
        color: #668071;
        font-size: .84rem;
        line-height: 1.4;
    }

    .result-card {
        background: linear-gradient(135deg, #ffffff 0%, #effaf2 100%);
        border: 1px solid #cce8d4;
        border-radius: 22px;
        padding: 1.5rem;
        box-shadow: 0 10px 28px rgba(19, 92, 55, .08);
    }

    .result-label {
        color: #63806e;
        text-transform: uppercase;
        letter-spacing: .08em;
        font-size: .75rem;
        font-weight: 800;
    }

    .result-name {
        color: #12623a;
        font-size: clamp(1.7rem, 3vw, 2.35rem);
        font-weight: 800;
        margin: .25rem 0 .4rem 0;
        text-transform: capitalize;
    }

    .small-note {
        color: #6b8375;
        font-size: .83rem;
    }

    div.stButton > button {
        background: linear-gradient(100deg, #137344, #27a363);
        color: white;
        border: 0;
        border-radius: 12px;
        padding: .72rem 1.2rem;
        font-weight: 800;
        min-height: 3rem;
        box-shadow: 0 7px 18px rgba(24, 126, 72, .18);
        transition: all .2s ease;
    }

    div.stButton > button:hover {
        background: linear-gradient(100deg, #0f5d36, #218b53);
        transform: translateY(-1px);
        color: white;
        border: 0;
    }

    [data-testid="stFileUploader"] {
        background: #ffffff;
        border: 1.5px dashed #8fc9a2;
        border-radius: 18px;
        padding: .8rem;
    }

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #dcebe0;
        padding: 1rem;
        border-radius: 16px;
    }
    
/* FIX TEXT VISIBILITY */
[data-testid="stMetricLabel"] {
    color: #365c48 !important;
}

[data-testid="stMetricValue"] {
    color: #16452f !important;
}

[data-testid="stMetricDelta"] {
    color: #365c48 !important;
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: #526f5e !important;
}

[data-testid="stDataFrame"] {
    color: #173b2b !important;
}

.stMarkdown p {
    color: #365c48;
}


    hr {
        border-color: #dcebe0;
    }

    .footer {
        color: #789082;
        text-align: center;
        font-size: .8rem;
        padding: 1.5rem 0 .5rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# MODEL SETTINGS
# ---------------------------------------------------------
class_names = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]

inference_transforms = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        ),
    ]
)


@st.cache_resource
def load_model():
    model_files = [
        "waste_classifier_fp16.pth",
        "waste_classifier_resnet18.pth",
    ]

    model_path = next(
        (file_name for file_name in model_files if os.path.exists(file_name)),
        None,
    )

    if model_path is None:
        raise FileNotFoundError(
            "Model file not found. Place waste_classifier_fp16.pth or "
            "waste_classifier_resnet18.pth in the same folder as app.py."
        )

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))

    checkpoint = torch.load(model_path, map_location="cpu")

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)
    model.eval()
    return model


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## ♻️ EcoVision")
    st.caption("AI-powered waste intelligence")
    st.markdown("---")

    st.markdown("### How it works")
    st.markdown(
        """
        1. **Upload** a clear image of one waste item.
        2. **Analyze** it using the trained AI model.
        3. **View** the predicted category and confidence.
        """
    )

    st.markdown("---")
    st.markdown("### Supported categories")
    category_icons = {
        "Cardboard": "📦",
        "Glass": "🍾",
        "Metal": "🥫",
        "Paper": "📄",
        "Plastic": "🧴",
        "Trash": "🗑️",
    }
    for category, emoji in category_icons.items():
        st.markdown(f"{emoji} **{category}**")

    st.markdown("---")
    st.caption("Model: ResNet-18")
    st.caption("Task: Image classification")


# ---------------------------------------------------------
# MAIN HEADER
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-tag">♻️ Smart waste sorting</div>
        <h1>Waste Classification</h1>
        <p>
            Turn a simple image into a smarter waste-sorting decision.
            Upload an item and let AI identify its category in seconds.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Feature cards
feature_columns = st.columns(3)
features = [
    ("🤖", "AI-powered", "ResNet-18 image classification"),
    ("⚡", "Quick analysis", "Get a prediction from an uploaded image"),
    ("🌱", "Cleaner choices", "Understand which waste category an item belongs to"),
]
for column, (icon, title, description) in zip(feature_columns, features):
    with column:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="card-icon">{icon}</div>
                <div class="card-title">{title}</div>
                <div class="card-copy">{description}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")
st.markdown('<div class="section-title">Try the classifier</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-subtitle">Upload a JPG, JPEG or PNG image of a waste item.</div>',
    unsafe_allow_html=True,
)

upload_col, preview_col = st.columns([1, 1.05], gap="large")

with upload_col:
    image_source = st.radio(
        "Choose how to provide the waste image",
        ["Upload image", "Use camera"],
        horizontal=True,
    )

    uploaded_file = None
    camera_file = None

    if image_source == "Upload image":
        uploaded_file = st.file_uploader(
            "Choose a waste image",
            type=["jpg", "jpeg", "png"],
            help="For best results, use a clear image with one main waste item.",
            key="waste_image_uploader",
        )
        image_file = uploaded_file
    else:
        camera_file = st.camera_input(
            "Take a photo of the waste item",
            help="Allow camera permission in your browser when prompted.",
        )
        image_file = camera_file

    st.markdown(
        """
        <div class="small-note">
            Supported formats: JPG, JPEG and PNG<br>
            Tip: Use a well-lit image with one main item clearly visible.
        </div>
        """,
        unsafe_allow_html=True,
    )

with preview_col:
    image = None
    if image_file is not None:
        image = Image.open(image_file).convert("RGB")
        st.image(
            image,
            caption="Image ready for analysis",
            use_container_width=True,
        )
    else:
        st.markdown(
            """
            <div class="info-card" style="min-height:245px; display:flex;
                 flex-direction:column; justify-content:center; align-items:center;
                 text-align:center;">
                <div style="font-size:3.2rem;">📷</div>
                <div class="card-title">Your image preview</div>
                <div class="card-copy">
                    Upload an image or take a photo to preview it here.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------
# CLASSIFICATION
# ---------------------------------------------------------
if image_file is not None:
    st.write("")
    classify_col, _ = st.columns([1, 2])
    with classify_col:
        classify_clicked = st.button(
            "♻️  Classify waste",
            use_container_width=True,
        )

    if classify_clicked:
        try:
            with st.spinner("AI is analyzing your image..."):
                model = load_model()
                image_tensor = inference_transforms(image).unsqueeze(0)

                with torch.no_grad():
                    outputs = model(image_tensor)
                    probabilities = torch.softmax(outputs[0], dim=0)

                predicted_index = torch.argmax(probabilities).item()
                predicted_class = class_names[predicted_index]
                confidence = probabilities[predicted_index].item() * 100

            st.write("")
            st.markdown('<div class="section-title">Analysis result</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">Predicted waste category</div>
                    <div class="result-name">♻️ {predicted_class}</div>
                    <div class="small-note">
                        The model's highest-scoring category for this image.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            metric_col1, metric_col2 = st.columns(2)
            with metric_col1:
                st.metric("Model confidence", f"{confidence:.2f}%")
            with metric_col2:
                st.metric("Categories checked", len(class_names))

            st.markdown('<div class="section-title">Category probability breakdown</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-subtitle">Compare the model scores across all six categories.</div>',
                unsafe_allow_html=True,
            )

            results = {
                class_names[i].capitalize(): float(probabilities[i].item())
                for i in range(len(class_names))
            }
            results_df = pd.DataFrame(
                {
                    "Category": list(results.keys()),
                    "Probability": [value * 100 for value in results.values()],
                }
            ).sort_values("Probability", ascending=False)

            chart_col, table_col = st.columns([1.2, 1])
            with chart_col:
                st.bar_chart(
                    results_df.set_index("Category"),
                    y="Probability",
                    horizontal=True,
                )
            with table_col:
                display_df = results_df.copy()
                display_df["Probability"] = display_df["Probability"].map(
                    lambda value: f"{value:.2f}%"
                )
                st.dataframe(
                    display_df,
                    hide_index=True,
                    use_container_width=True,
                )

            top3 = torch.topk(probabilities, k=3)
            st.markdown("**Top 3 possible categories**")
            for score, index in zip(top3.values.tolist(), top3.indices.tolist()):
                st.write(f"- {class_names[index].capitalize()}: {score * 100:.2f}%")

            st.caption(
                "Note: Confidence is the model's predicted probability, "
                "not a guarantee that the classification is correct. "
                "If the top scores are close, the model is uncertain."
            )

        except Exception as error:
            st.error(f"Could not classify this image: {error}")

st.markdown("---")
st.markdown(
    """
    <div class="footer">
        EcoVision · AI Waste Classification · Powered by ResNet-18
    </div>
    """,
    unsafe_allow_html=True,
)
