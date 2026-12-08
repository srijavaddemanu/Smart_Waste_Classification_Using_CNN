import streamlit as st
import numpy as np
import cv2
import pickle
import os
from PIL import Image
from tensorflow.keras.models import load_model

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smart Waste AI",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>


.stApp {
    background: #101914;
    color: #FFFFFF;
}

/* Main text */
.stApp p,
.stApp label,
.stApp span,
.stApp li,
.stApp .stMarkdown {
    color: #F1F5F2;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #14251B !important;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Sidebar radio buttons */
[data-testid="stSidebar"] [role="radiogroup"] label {
    color: #FFFFFF !important;
}

/* Main headings */
h1, h2, h3, h4 {
    color: #FFFFFF !important;
}

/* Upload section */
[data-testid="stFileUploader"] {
    background: #1B2B21 !important;
    border: 1px dashed #65D98A !important;
    border-radius: 14px;
}

[data-testid="stFileUploader"] * {
    color: #FFFFFF !important;
}

/* Prediction result */
.result-card {
    background: #193D29 !important;
    border: 1px solid #65D98A;
    border-radius: 18px;
    padding: 25px;
}

.result-label {
    color: #FFFFFF !important;
}

.result-name {
    color: #80E5A0 !important;
    font-size: 34px;
    font-weight: 800;
}

/* Metric text */
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    color: #FFFFFF !important;
}

/* Progress bar */
.stProgress label {
    color: #FFFFFF !important;
}

/* Buttons */
.stButton > button {
    background: #239B56 !important;
    color: #FFFFFF !important;
    border: none;
    border-radius: 10px;
    font-weight: bold;
}

.stButton > button:hover {
    background: #187A41 !important;
    color: #FFFFFF !important;
}

/* Footer */
footer {
    visibility: hidden;
}

/* File uploader browse button */
[data-testid="stFileUploader"] button {
    background-color: #239B56 !important;
    color: #FFFFFF !important;
    border: 1px solid #65D98A !important;
    border-radius: 8px !important;
}

/* Browse button text and icon */
[data-testid="stFileUploader"] button * {
    color: #FFFFFF !important;
}

/* Upload instructions */
[data-testid="stFileUploader"] section {
    background-color: #1B2B21 !important;
    color: #FFFFFF !important;
}

[data-testid="stFileUploader"] small {
    color: #DDE9DF !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL AND LABEL ENCODER
# ==========================================

@st.cache_resource
def load_cnn_model():
    return load_model("waste_classification_cnn.keras")


@st.cache_resource
def load_encoder():
    with open("label_encoder.pkl", "rb") as file:
        return pickle.load(file)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# ♻️ Smart Waste AI")
    st.caption("Intelligent Waste Recognition")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["🏠 Home", "🔍 Classify Waste", "📚 About Project"]
    )

    st.divider()

    st.markdown("### 🧠 Model Information")
    st.write("Architecture: CNN")
    st.write("Input Size: 64 × 64")
    st.write("Categories: 12")
    st.write("Test Accuracy: 74.73%")

    st.divider()

    st.caption("Powered by Deep Learning")


# ==========================================
# LOAD RESOURCES
# ==========================================

try:
    model = load_cnn_model()
    label_encoder = load_encoder()
except Exception as e:
    st.error(f"Unable to load model or encoder: {e}")
    st.stop()


# ==========================================
# HOME PAGE
# ==========================================

if page == "🏠 Home":

    st.markdown(
        '<div class="main-title">♻️ Smart Waste Classification</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI-powered waste recognition and intelligent classification system</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div style="
        background:linear-gradient(120deg,#1D3828,#254C34);
        padding:35px;
        border-radius:20px;
        border:1px solid #477957;
        margin-bottom:25px;
    ">
        <h1 style="color:#E8F5E9;font-size:32px;">
            Make Waste Sorting Smarter 🌱
        </h1>
        <p style="color:#C6DDCC;font-size:16px;">
            Upload an image and let our Convolutional Neural Network
            identify the waste category in seconds.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <div class="card-label">TOTAL IMAGES</div>
            <div class="card-value">15,515</div>
            <p style="color:#A8B9AD;">Training dataset</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <div class="card-label">WASTE CATEGORIES</div>
            <div class="card-value">12</div>
            <p style="color:#A8B9AD;">Classification classes</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <div class="card-label">TEST ACCURACY</div>
            <div class="card-value">74.73%</div>
            <p style="color:#A8B9AD;">CNN model performance</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">What can this AI identify?</div>',
        unsafe_allow_html=True
    )

    categories = [
        "🔋 Battery",
        "🌿 Biological",
        "🍾 Brown Glass",
        "📦 Cardboard",
        "👕 Clothes",
        "🟢 Green Glass",
        "🥫 Metal",
        "📄 Paper",
        "🧴 Plastic",
        "👟 Shoes",
        "🗑️ Trash",
        "🥛 White Glass"
    ]

    cols = st.columns(4)

    for i, category in enumerate(categories):
        with cols[i % 4]:
            st.markdown(
                f"""
                <div style="
                    background:#1B2B21;
                    border:1px solid #314B39;
                    padding:15px;
                    border-radius:12px;
                    text-align:center;
                    margin-bottom:12px;
                    color:#DDF3E2;
                ">
                {category}
                </div>
                """,
                unsafe_allow_html=True
            )

    st.info("Go to 'Classify Waste' in the sidebar to test your model.")


# ==========================================
# CLASSIFICATION PAGE
# ==========================================

elif page == "🔍 Classify Waste":

    st.markdown(
        '<div class="main-title">Image Classification 🔍</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Upload a waste image and discover its category using CNN.</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose a waste image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("### Uploaded Image")
            st.image(image, use_container_width=True)

        with col2:
            st.markdown("### Image Details")
            st.write(f"**File:** {uploaded_file.name}")
            st.write(f"**Dimensions:** {image.width} × {image.height}")
            st.write("**Format:** RGB")

        st.divider()

        if st.button("✨ Classify Waste", use_container_width=True):

            with st.spinner("AI is analyzing your image..."):

                # Convert RGB to BGR to match training preprocessing
                img = np.array(image)
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

                # Resize
                img = cv2.resize(img, (64, 64))

                # Normalize
                img = img.astype("float32") / 255.0

                # Add batch dimension
                img = np.expand_dims(img, axis=0)

                # Prediction
                prediction = model.predict(img, verbose=0)

                predicted_index = int(np.argmax(prediction[0]))

                category = label_encoder.inverse_transform(
                    [predicted_index]
                )[0]

                confidence = float(
                    prediction[0][predicted_index] * 100
                )

                top_indices = np.argsort(
                    prediction[0]
                )[-3:][::-1]

            st.markdown("## 🎯 Classification Result")

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">PREDICTED WASTE CATEGORY</div>
                    <div class="result-name">{category.title()}</div>
                    <p style="color:#D3E9D9;">
                        Your image has been classified successfully.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.markdown("### 📊 Top 3 Predictions")

            for index in top_indices:

                class_name = label_encoder.inverse_transform(
                    [int(index)]
                )[0]

                probability = float(prediction[0][index])

                st.write(
                    f"**{class_name.title()}** — {probability * 100:.2f}%"
                )

                st.progress(probability)

            if confidence < 60:
                st.warning(
                    "The model has relatively low confidence. "
                    "Consider testing with a clearer image."
                )

    else:
        st.markdown("""
        <div style="
            background:#1B2B21;
            border:1px dashed #5D966D;
            border-radius:18px;
            padding:45px 20px;
            text-align:center;
        ">
            <div style="font-size:55px;">📸</div>
            <h3 style="color:#E8F5E9;">Ready to classify?</h3>
            <p style="color:#A8B9AD;">
                Upload a JPG, JPEG or PNG image to get started.
            </p>
        </div>
        """, unsafe_allow_html=True)


# ==========================================
# ABOUT PROJECT PAGE
# ==========================================

elif page == "📚 About Project":

    st.markdown(
        '<div class="main-title">About This Project 🌱</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Understanding the technology behind Smart Waste AI</div>',
        unsafe_allow_html=True
    )

    st.markdown("### 🎯 Project Objective")

    st.write("""
    The objective of this project is to classify waste images
    into different categories using a Convolutional Neural Network.
    It aims to support smarter waste identification and sorting.
    """)

    st.markdown("### 🧠 Technology Stack")

    st.write("""
    - Python
    - TensorFlow and Keras
    - Convolutional Neural Network (CNN)
    - OpenCV
    - NumPy
    - Scikit-learn
    - Streamlit
    """)

    st.markdown("### ⚙️ Model Architecture")

    st.write("""
    1. Input Image: 64 × 64 × 3
    2. Convolutional Layer: 32 filters
    3. Max Pooling
    4. Convolutional Layer: 64 filters
    5. Max Pooling
    6. Flatten Layer
    7. Dense Layer: 128 neurons
    8. Dropout: 0.3
    9. Output Layer: 12 classes with Softmax
    """)

    st.markdown("### 📈 Model Performance")

    st.write("Training Accuracy: 78.80%")
    st.write("Testing Accuracy: 74.73%")

    st.caption(
        "Developed using Deep Learning and Computer Vision."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#81988A;padding:15px;">
        ♻️ Smart Waste AI | CNN Based Image Classification
        <br>
        Building a cleaner and smarter future 🌍
    </div>
    """,
    unsafe_allow_html=True
)
