"""Streamlit deployment of the notebook's insect classifier and Grad-CAM engine."""
import os
from pathlib import Path
from threading import RLock

# Limit CPU thread usage on shared hosting; no GPU is needed.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

st.set_page_config(page_title="Insect Classification & Grad-CAM", page_icon="🦋", layout="wide")

CLASS_NAMES = (
    "Ant", "Blister_beetle", "Butterfly", "Dragonfly", "Fly",
    "Grasshopper", "Jewel_Bug", "Orange_Leaf_Beetle", "Weevils",
)
DISPLAY_NAMES = tuple(name.replace("_", " ") for name in CLASS_NAMES)
AUTO_TARGET = "Auto (Predicted Class)"
IMG_SIZE = (224, 224)
MODEL_DIR = Path(__file__).resolve().parent
RESAMPLE = Image.Resampling.BILINEAR


@st.cache_resource(show_spinner="Loading EfficientNetB0 model…")
def load_engine():
    # The original checkpoint filename takes precedence; also accept the common alternative.
    candidates = [MODEL_DIR / "best_efficientnetb0.keras", MODEL_DIR / "best_model.keras"]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError("Upload best_efficientnetb0.keras beside app.py (or use best_model.keras).")
    model = tf.keras.models.load_model(path, compile=False)
    if tuple(model.input_shape[1:]) != (224, 224, 3) or int(model.output_shape[-1]) != len(CLASS_NAMES):
        raise ValueError("The saved model must accept 224 × 224 RGB images and output nine classes.")
    backbone = next((layer for layer in model.layers if "efficientnet" in layer.name.lower()), None)
    if backbone is None:
        raise ValueError("Could not locate the EfficientNet backbone in the saved model.")
    base_idx = model.layers.index(backbone)
    head_layers = tuple(model.layers[base_idx + 1:])
    grad_model = tf.keras.Model(backbone.input, [backbone.get_layer("top_conv").output, backbone.output])
    return grad_model, head_layers, RLock()


def prepare_image(image):
    # The original notebook uses bilinear resize, RGB, float32, and 0–255 inputs.
    # EfficientNetB0 already contains the rescaling layer. Do NOT divide by 255.
    rgb = image.convert("RGB").resize(IMG_SIZE, RESAMPLE)
    array = np.asarray(rgb, dtype=np.float32)
    return rgb, tf.convert_to_tensor(array[None, ...], dtype=tf.float32)


def predict_and_explain(image, target):
    rgb, batch = prepare_image(image)
    grad_model, head_layers, lock = load_engine()
    with lock:
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            # Explicitly watch the input before the frozen backbone executes.
            # This records the path from top_conv to the classifier output.
            tape.watch(batch)
            conv_output, base_output = grad_model(batch, training=False)
            tape.watch(conv_output)
            x = base_output
            for layer in head_layers:
                x = layer(x, training=False)
            probs = x[0]
            pred_idx = int(tf.argmax(probs).numpy())
            grad_idx = pred_idx if target == AUTO_TARGET else DISPLAY_NAMES.index(target)
            score = x[:, grad_idx]
        grads = tape.gradient(score, conv_output)
        if grads is None:
            raise RuntimeError("Grad-CAM gradients could not be computed from top_conv.")
        weights = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.squeeze(conv_output[0] @ weights[..., tf.newaxis])
        heatmap = tf.nn.relu(heatmap)
        heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
        heatmap_np = heatmap.numpy()
        probs_np = probs.numpy()
    if not np.all(np.isfinite(probs_np)) or not np.all(np.isfinite(heatmap_np)):
        raise RuntimeError("The model produced non-finite values.")
    # Same JET lookup and bilinear heatmap resizing as the original notebook.
    jet_colors = matplotlib.colormaps["jet"](np.arange(256))[:, :3]
    heatmap_uint8 = np.uint8(255 * np.clip(heatmap_np, 0, 1))
    heatmap_rgb = np.uint8(255 * jet_colors[heatmap_uint8])
    heatmap_img = Image.fromarray(heatmap_rgb).resize(IMG_SIZE, RESAMPLE)
    return {"image": rgb, "heatmap": heatmap_img, "probs": probs_np,
            "pred_idx": pred_idx, "grad_idx": grad_idx,
            "has_activation": bool(np.max(heatmap_np) > 0)}


def make_overlay(original, heatmap, alpha):
    img = np.asarray(original, dtype=np.float32)
    hm = np.asarray(heatmap, dtype=np.float32)
    return Image.fromarray(np.clip((1 - alpha) * img + alpha * hm, 0, 255).astype(np.uint8))


st.title("🦋 Insect Classification & Grad-CAM Visualizer")
st.markdown("**An Explainable Deep Learning Framework for Robust Insect Classification Using a Diverse Bangladeshi Agricultural Insect Image Dataset**")
st.caption("Upload an insect image to classify it and inspect the regions that contribute to the model's prediction.")

with st.sidebar:
    st.header("Research information")
    st.write("Developed by Imamul Hossen")
    st.write("Model: EfficientNetB0")
    st.write("Input: 224 × 224 RGB")
    st.write("Supported classes: 9")
    with st.expander("View supported classes", expanded=True):
        st.write(" • ".join(DISPLAY_NAMES))
    st.divider()
    st.caption("Research prototype. Confidence scores are not guarantees of correctness. The model only predicts among its nine trained classes.")

left, right = st.columns([1, 1.15], gap="large")
with left:
    st.subheader("Upload & analysis settings")
    uploaded = st.file_uploader("Upload insect image", type=["jpg", "jpeg", "png"])
    threshold = st.slider("Positive result confidence threshold", 0.10, 0.99, 0.50, 0.05)
    alpha = st.slider("Grad-CAM overlay opacity (alpha)", 0.10, 0.85, 0.45, 0.05)
    target = st.selectbox("Grad-CAM target class", [AUTO_TARGET, *DISPLAY_NAMES])
    analyze = st.button("Classify & Generate Grad-CAM", type="primary", use_container_width=True, disabled=uploaded is None)
    image = None
    if uploaded is not None:
        try:
            with Image.open(uploaded) as decoded:
                if decoded.width * decoded.height > 25_000_000:
                    raise ValueError("Please upload an image smaller than 25 megapixels.")
                image = decoded.convert("RGB")
            preview = image.copy()
            preview.thumbnail((700, 700))
            st.image(preview, caption="Uploaded image", use_container_width=True)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            st.error(f"Unable to open image: {exc}")

# Recompute only when image or explanation target changes, or when the user
# requests it. Confidence threshold and overlay opacity are inexpensive UI edits.
import hashlib
key = (hashlib.sha256(uploaded.getvalue()).hexdigest(), target) if uploaded is not None and image is not None else None
if key is None:
    st.session_state.pop("analysis_result", None)
    st.session_state.pop("analysis_key", None)

with right:
    st.subheader("Classification results")
    if key is not None:
        if analyze or st.session_state.get("analysis_key") != key:
            st.session_state.pop("analysis_result", None)
            st.session_state.pop("analysis_key", None)
            try:
                with st.spinner("Classifying and generating Grad-CAM…"):
                    st.session_state["analysis_result"] = predict_and_explain(image, target)
                    st.session_state["analysis_key"] = key
            except Exception as exc:
                st.error("Analysis failed. Check the model file and deployment logs.")
                st.exception(exc)
        result = st.session_state.get("analysis_result")
        if result is not None:
            confidence = float(result["probs"][result["pred_idx"]])
            name = DISPLAY_NAMES[result["pred_idx"]]
            if confidence >= threshold:
                st.success(f"Positive result: {name}")
            else:
                st.warning(f"Low confidence / uncertain — closest match: {name}")
            st.metric("Confidence score", f"{confidence:.2%}")
            st.caption(f"Grad-CAM target class: {DISPLAY_NAMES[result['grad_idx']]}")
            st.markdown("**Top 5 class probabilities**")
            ranked = np.argsort(result["probs"])[::-1]
            for i in ranked[:5]:
                p = float(result["probs"][i])
                st.progress(float(np.clip(p, 0, 1)), text=f"{DISPLAY_NAMES[i]} — {p:.2%}")
            with st.expander("All nine class probabilities"):
                for i in ranked:
                    st.write(f"{DISPLAY_NAMES[i]}: {float(result['probs'][i]):.2%}")
    else:
        st.info("Upload a valid insect image to begin.")

result = st.session_state.get("analysis_result") if key is not None else None
if result is not None:
    st.divider()
    st.subheader("Explainable AI — Grad-CAM")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(result["image"], caption="Original image (model input)", use_container_width=True)
    with c2:
        st.image(result["heatmap"], caption="Grad-CAM heatmap", use_container_width=True)
    with c3:
        st.image(make_overlay(result["image"], result["heatmap"], alpha), caption="Grad-CAM overlay", use_container_width=True)
    if not result["has_activation"]:
        st.warning("No positive Grad-CAM activation was found for this target class.")
    st.caption("Warmer colors indicate higher positive contribution to the selected class score. Grad-CAM is an explanatory visualization, not proof of correct classification.")
