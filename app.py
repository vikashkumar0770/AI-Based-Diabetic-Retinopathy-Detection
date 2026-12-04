import io
import base64
import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import cv2
import matplotlib
import matplotlib.cm as cm

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

from class_names import CLASS_NAMES

# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="AI Diabetic Retinopathy Detection",
    page_icon="👁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==========================================
# Custom CSS
# ==========================================

st.markdown(
    """
<style>
.main{ background-color:#0f172a; }
h1,h2,h3{ color:white; }
div[data-testid="stMetricValue"]{ color:#00ff88; }
div[data-testid="stMetricLabel"]{ color:white; }
.stButton>button{
    width:100%;
    border-radius:12px;
    height:50px;
    font-size:18px;
}
.block-container{ padding-top:1rem; }
</style>
""",
    unsafe_allow_html=True,
)

# ==========================================
# Helpers
# ==========================================

def show_image(img, caption=None):
    """
    Displays an image reliably.
    - Always converts to a uint8 numpy array (avoids PIL/JPEG metadata issues
      that cause broken-image icons).
    - Works on both old and new Streamlit versions.
    """
    arr = np.array(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype("uint8")

    # Embed the image directly in the page as base64.
    # This bypasses Streamlit's /media/ file server completely, which is what
    # fails when you see a broken-image icon.
    pil_img = Image.fromarray(arr)
    pil_img.thumbnail((900, 900))
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    caption_html = (
        f"<p style='text-align:center;color:#aaa;font-size:14px'>{caption}</p>"
        if caption
        else ""
    )
    st.markdown(
        f"<img src='data:image/jpeg;base64,{b64}' "
        f"style='width:100%;border-radius:10px;'/>{caption_html}",
        unsafe_allow_html=True,
    )


def show_dataframe(df):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True)


# ==========================================
# Load Model
# ==========================================

@st.cache_resource
def load_my_model():
    return load_model("best_model.keras")


try:
    model = load_my_model()
except Exception as e:
    st.error(f"Model load nahi ho paya / Could not load model: {e}")
    st.stop()

# Normalize CLASS_NAMES to a list (works for dict or list)
if isinstance(CLASS_NAMES, dict):
    CLASS_NAMES_LIST = [CLASS_NAMES[i] for i in sorted(CLASS_NAMES.keys())]
else:
    CLASS_NAMES_LIST = list(CLASS_NAMES)

# ==========================================
# Grad-CAM Helper Functions
# ==========================================

CONV_TYPES = (
    tf.keras.layers.Conv2D,
    tf.keras.layers.SeparableConv2D,
    tf.keras.layers.DepthwiseConv2D,
)


def find_last_conv_layer(keras_model):
    """Recursively finds the last Conv-type layer (also inside nested models)."""
    for layer in reversed(keras_model.layers):
        if isinstance(layer, tf.keras.Model):
            found = find_last_conv_layer(layer)
            if found is not None:
                return found
        elif isinstance(layer, CONV_TYPES):
            return layer
    return None


def _find_nested_parent(keras_model, conv_layer):
    """Returns (index, sub_model) of the top-level nested model containing conv_layer."""
    for i, layer in enumerate(keras_model.layers):
        if isinstance(layer, tf.keras.Model):
            if conv_layer in layer.layers or find_last_conv_layer(layer) is conv_layer:
                return i, layer
    return None, None


def _normalize_heatmap(heatmap):
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def make_gradcam_heatmap(img_array, model, conv_layer, pred_index):
    """
    Grad-CAM that works for both flat models and models with a nested
    backbone (e.g. EfficientNetB0 wrapped as a layer).
    """
    img_tensor = tf.convert_to_tensor(img_array)

    # --- Attempt 1: direct grad model (flat models) ---
    try:
        grad_model = tf.keras.models.Model(
            inputs=model.inputs, outputs=[conv_layer.output, model.output]
        )
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_tensor)
            class_channel = predictions[:, pred_index]
        grads = tape.gradient(class_channel, conv_outputs)
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.squeeze(conv_outputs[0] @ pooled[..., tf.newaxis])
        return _normalize_heatmap(heatmap)
    except Exception:
        pass

    # --- Attempt 2: nested backbone, run layers manually ---
    idx, base = _find_nested_parent(model, conv_layer)
    if base is None:
        raise ValueError("Could not locate the convolution layer inside the model.")

    inner = tf.keras.models.Model(
        inputs=base.inputs, outputs=[conv_layer.output, base.output]
    )

    with tf.GradientTape() as tape:
        x = img_tensor
        for layer in model.layers[:idx]:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            x = layer(x)
        conv_outputs, x = inner(x)
        for layer in model.layers[idx + 1:]:
            x = layer(x)
        class_channel = x[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.squeeze(conv_outputs[0] @ pooled[..., tf.newaxis])
    return _normalize_heatmap(heatmap)


def overlay_heatmap_on_image(original_image, heatmap, alpha=0.4):
    """Blends the Grad-CAM heatmap with the original retina image."""
    base_image = np.array(original_image.resize((224, 224)))

    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    try:
        jet = matplotlib.colormaps["jet"]
    except AttributeError:
        jet = cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = np.uint8(jet_colors[heatmap_uint8] * 255)

    blended = (1 - alpha) * base_image + alpha * jet_heatmap
    return np.clip(blended, 0, 255).astype("uint8")


def draw_circle_on_hotspot(original_image, heatmap, threshold=0.6):
    """Draws a red circle around the strongest activation region."""
    base_image = np.array(original_image.resize((224, 224))).copy()

    heatmap_resized = cv2.resize(heatmap, (224, 224))
    binary_mask = np.uint8(heatmap_resized >= threshold) * 255

    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:
        largest = max(contours, key=cv2.contourArea)
        (x, y), radius = cv2.minEnclosingCircle(largest)
        cv2.circle(
            base_image, (int(x), int(y)), max(int(radius), 15), (255, 0, 0), 3
        )

    return base_image


# ==========================================
# Disease Information
# ==========================================

disease_info = {
    0: {
        "name": "No Diabetic Retinopathy",
        "hindi": "रेटिना सामान्य दिखाई दे रही है। किसी प्रकार की डायबिटिक रेटिनोपैथी नहीं मिली।",
        "english": "No Diabetic Retinopathy Detected.",
        "severity": "Normal",
        "recommendation_hindi": "✔ नियमित Eye Checkup कराते रहें।",
        "recommendation_english": "✔ Continue Regular Eye Checkup.",
    },
    1: {
        "name": "Mild Diabetic Retinopathy",
        "hindi": "प्रारंभिक स्तर की डायबिटिक रेटिनोपैथी पाई गई है।",
        "english": "Mild Diabetic Retinopathy Detected.",
        "severity": "Low",
        "recommendation_hindi": "✔ Blood Sugar नियंत्रित रखें।",
        "recommendation_english": "✔ Maintain Blood Sugar.",
    },
    2: {
        "name": "Moderate Diabetic Retinopathy",
        "hindi": "मध्यम स्तर की डायबिटिक रेटिनोपैथी पाई गई है।",
        "english": "Moderate Diabetic Retinopathy Detected.",
        "severity": "Medium",
        "recommendation_hindi": "✔ Eye Specialist से सलाह लें।",
        "recommendation_english": "✔ Consult Ophthalmologist.",
    },
    3: {
        "name": "Severe Diabetic Retinopathy",
        "hindi": "गंभीर स्तर की डायबिटिक रेटिनोपैथी पाई गई है।",
        "english": "Severe Diabetic Retinopathy Detected.",
        "severity": "High",
        "recommendation_hindi": "✔ तुरंत उपचार कराएं।",
        "recommendation_english": "✔ Immediate Treatment Recommended.",
    },
    4: {
        "name": "Proliferative Diabetic Retinopathy",
        "hindi": "रेटिना में अत्यधिक गंभीर अवस्था की डायबिटिक रेटिनोपैथी पाई गई है।",
        "english": "Proliferative Diabetic Retinopathy Detected.",
        "severity": "Critical",
        "recommendation_hindi": "✔ तुरंत अस्पताल जाएँ।",
        "recommendation_english": "✔ Immediate Hospital Visit Required.",
    },
}

# ==========================================
# Title
# ==========================================

st.title("👁 AI Based Diabetic Retinopathy Detection")
st.caption("Build: v3-base64-images")  # if you don't see this line, the new code is NOT deployed yet

st.markdown(
    """
### Upload Retina Fundus Image

AI will analyse the Retina and generate a professional bilingual medical report.

---

### रेटिना इमेज अपलोड करें

AI आपकी रेटिना इमेज का विश्लेषण करके हिंदी एवं अंग्रेज़ी दोनों भाषाओं में रिपोर्ट तैयार करेगा।
"""
)

uploaded_file = st.file_uploader(
    "Choose Retina Image", type=["png", "jpg", "jpeg"]
)

# ==========================================
# Image Upload & Prediction
# ==========================================

if uploaded_file is not None:

    # Load image safely (fixes WhatsApp/EXIF orientation + color profile issues)
    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")
    except Exception as e:
        st.error(f"Image open nahi ho payi / Could not read image: {e}")
        st.stop()

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("🖼 Uploaded Retina Image")
        show_image(image)

    # Preprocessing
    img = image.resize((224, 224))
    img_array = img_to_array(img).astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    with st.spinner("Analysing retina image..."):
        prediction = model.predict(img_array, verbose=0)

    predicted_class = int(np.argmax(prediction))
    confidence = float(np.max(prediction)) * 100
    probabilities = prediction[0] * 100

    info = disease_info.get(predicted_class)
    if info is None:
        st.error(f"Unexpected predicted class: {predicted_class}")
        st.stop()

    with col2:
        st.subheader("🤖 AI Diagnosis")
        if predicted_class == 0:
            st.success(info["name"])
        elif predicted_class in (1, 2):
            st.warning(info["name"])
        else:
            st.error(info["name"])

        st.metric("Confidence", f"{confidence:.2f}%")
        st.progress(min(max(confidence / 100, 0.0), 1.0))
        st.metric("Severity", info["severity"])

        if confidence < 60:
            st.warning(
                "⚠️ Low confidence prediction. Image quality may be poor — "
                "please upload a clearer fundus image."
            )

        st.caption(
            "⚠️ AI-generated result for educational use only. "
            "It is not a medical diagnosis — please consult an Ophthalmologist."
        )

    st.divider()

    # ------------------------------------------
    # Probabilities
    # ------------------------------------------

    st.subheader("📊 Prediction Probability")

    n = min(len(CLASS_NAMES_LIST), len(probabilities))
    probability_df = pd.DataFrame(
        {
            "Disease": CLASS_NAMES_LIST[:n],
            "Probability (%)": np.round(probabilities[:n], 2),
        }
    )

    show_dataframe(probability_df)

    try:
        st.bar_chart(probability_df.set_index("Disease"), width="stretch")
    except TypeError:
        st.bar_chart(probability_df.set_index("Disease"), use_container_width=True)

    st.divider()

    # ------------------------------------------
    # Grad-CAM
    # ------------------------------------------

    st.subheader("🔍 AI Attention Map")

    if predicted_class != 0:
        try:
            conv_layer = find_last_conv_layer(model)
            if conv_layer is None:
                raise ValueError("No Conv2D-type layer found in the model.")

            with st.spinner("Generating attention map..."):
                heatmap = make_gradcam_heatmap(
                    img_array, model, conv_layer, pred_index=predicted_class
                )

            col3, col4 = st.columns(2)

            with col3:
                st.markdown("**Heatmap Overlay**")
                show_image(overlay_heatmap_on_image(image, heatmap))

            with col4:
                st.markdown("**Marked Suspicious Region**")
                show_image(draw_circle_on_hotspot(image, heatmap, threshold=0.6))

            st.caption(
                "🔴 Red circle us region ko highlight karta hai jaha model ko "
                "sabse zyada abnormality dikhi."
            )

        except Exception as e:
            st.warning(f"Attention map generate nahi ho payi: {e}")
    else:
        st.info("✅ Image normal hai — koi suspicious region marking ki zaroorat nahi.")

    st.divider()

    # ------------------------------------------
    # Medical Report
    # ------------------------------------------

    st.header("🩺 AI Medical Report")

    left, right = st.columns(2)

    with left:
        st.markdown("## 📄 हिंदी रिपोर्ट")
        st.info(info["hindi"])
        st.markdown("### 💊 सुझाव")
        st.success(info["recommendation_hindi"])

    with right:
        st.markdown("## 📄 English Report")
        st.info(info["english"])
        st.markdown("### 💊 Recommendation")
        st.success(info["recommendation_english"])

    st.divider()

    # ------------------------------------------
    # Summary
    # ------------------------------------------

    st.subheader("📋 AI Prediction Summary")

    summary = f"""Disease Detected : {info['name']}

Confidence : {confidence:.2f} %

Severity : {info['severity']}

This AI prediction is intended only for educational purposes.

Please consult a qualified Ophthalmologist for final diagnosis.
"""

    st.text_area("Summary", summary, height=200)

    # ------------------------------------------
    # Download Report
    # ------------------------------------------

    report = f"""==========================================
AI DIABETIC RETINOPATHY DETECTION REPORT
==========================================

Disease:
{info["name"]}

Confidence:
{confidence:.2f} %

Severity:
{info["severity"]}

------------------------------------------

Hindi Report

{info["hindi"]}

------------------------------------------

English Report

{info["english"]}

------------------------------------------

Recommendation (Hindi)

{info["recommendation_hindi"]}

------------------------------------------

Recommendation (English)

{info["recommendation_english"]}

------------------------------------------

Disclaimer: This report is AI-generated for educational and research
purposes only. It is not a substitute for professional medical advice.

==========================================
"""

    st.download_button(
        "📥 Download Medical Report",
        report,
        file_name="Diabetic_Retinopathy_Report.txt",
        mime="text/plain",
    )

    st.divider()

    st.markdown(
        """
---
### 👨‍⚕️ AI Medical Assistant

This application uses **EfficientNetB0** for Diabetic Retinopathy Detection.

**Disclaimer:** This AI prediction is only for educational and research purposes.

Always consult an Ophthalmologist for medical advice.

Developed using TensorFlow • Streamlit • Python

© 2025
"""
    )
