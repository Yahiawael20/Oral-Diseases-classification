"""
Oral Disease Classification — Gradio Web App
=============================================
Serves the EfficientNetB0 model trained in `oral-diseases-image-classification.ipynb`.
 
Classes (alphabetical order — matches Keras `ImageDataGenerator.flow_from_dataframe`
class_indices, which is how the model's output layer is ordered):
    0 Calculus
    1 Caries
    2 Gingivitis
    3 Hypodontia
    4 Tooth Discoloration
    5 Ulcers
 
Preprocessing matches training exactly: images are resized to 224x224 and fed to the
model as raw 0-255 RGB pixel values (no manual /255 division). This is correct because
`keras.applications.EfficientNetB0` has rescaling/normalization baked into the graph,
and the notebook's test/val generators used `ImageDataGenerator()` with no `rescale`
argument.
 
Run with:
    pip install -r requirements.txt
    python app.py
 
Place your trained model file (EfficientNetB0_OralDisease.keras or .h5) in the same
folder as this script before running.
"""
 
import io
import os
 
import gradio as gr
import matplotlib
 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, UnidentifiedImageError
 
# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
 
MODEL_PATH_CANDIDATES = [
    "EfficientNetB0_OralDisease.keras",
    "EfficientNetB0_OralDisease.h5",
]
IMG_SIZE = (224, 224)
MAX_IMAGES = 12  # maximum number of images displayed/predicted at once
 
CLASS_NAMES = [
    "Calculus",
    "Caries",
    "Gingivitis",
    "Hypodontia",
    "Tooth Discoloration",
    "Ulcers",
]
 
CLASS_INFO = {
    "Calculus": "Hardened plaque (tartar) that has mineralized on the tooth surface.",
    "Caries": "Tooth decay / cavities caused by bacterial acid erosion of enamel.",
    "Gingivitis": "Inflammation of the gums — an early, reversible stage of gum disease.",
    "Hypodontia": "Congenital absence of one or more teeth.",
    "Tooth Discoloration": "Staining or abnormal coloring of the tooth surface.",
    "Ulcers": "Mouth ulcers / sores on the oral mucosa.",
}
 
CLASS_COLOR = "#2563EB"
PRED_COLOR = "#16A34A"
 
# --------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------
 
MODEL = None
MODEL_ERROR = None
 
 
def _load_model():
    # Local import so the script can still start (and show a clear error in the UI)
    # even if TensorFlow isn't installed yet.
    from tensorflow import keras
 
    for path in MODEL_PATH_CANDIDATES:
        if os.path.exists(path):
            return keras.models.load_model(path)
    raise FileNotFoundError(
        "No model file found. Place 'EfficientNetB0_OralDisease.keras' "
        "(or '.h5') in the same folder as app.py."
    )
 
 
try:
    MODEL = _load_model()
    # Warm up the graph once so the first real prediction isn't slow.
    MODEL.predict(np.zeros((1, IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.float32), verbose=0)
except Exception as exc:  # noqa: BLE001 - want to surface any load error in the UI
    MODEL_ERROR = str(exc)
 
 
# --------------------------------------------------------------------------------------
# Inference helpers
# --------------------------------------------------------------------------------------
 
 
def load_and_validate_image(file_obj):
    """Open + verify an uploaded file. Returns (PIL.Image, filename) or (None, error_msg)."""
    path = file_obj.name if hasattr(file_obj, "name") else file_obj
    filename = os.path.basename(path)
    try:
        img = Image.open(path)
        img.verify()  # cheap corruption check
        img = Image.open(path).convert("RGB")  # reopen: verify() invalidates the handle
        return img, filename
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, f"⚠️ **{filename}** — could not be read as an image ({exc}). Skipped."
 
 
def preprocess(pil_img: Image.Image) -> np.ndarray:
    """Resize to the model's expected input size. Keep raw 0-255 pixel values."""
    resized = pil_img.resize(IMG_SIZE)
    return np.array(resized, dtype=np.float32)
 
 
def predict_batch(pil_images):
    """Single batched forward pass for speed, returns array of shape (N, num_classes)."""
    batch = np.stack([preprocess(img) for img in pil_images], axis=0)
    return MODEL.predict(batch, verbose=0)
 
 
def make_bar_chart(probs: np.ndarray, predicted_idx: int) -> plt.Figure:
    order = np.argsort(probs)[::-1]
    names = [CLASS_NAMES[i] for i in order]
    values = [probs[i] * 100 for i in order]
    colors = [PRED_COLOR if i == predicted_idx else CLASS_COLOR for i in order]
 
    fig, ax = plt.subplots(figsize=(5, 3))
    bars = ax.barh(names, values, color=colors)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probability (%)")
    ax.spines[["top", "right"]].set_visible(False)
    for bar, val in zip(bars, values):
        ax.text(
            min(val + 2, 96),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=9,
        )
    fig.tight_layout()
    plt.close(fig)
    return fig
 
 
# --------------------------------------------------------------------------------------
# Gradio callback
# --------------------------------------------------------------------------------------
 
 
def run_prediction(files):
    n_slots = MAX_IMAGES
 
    # Base "everything hidden" state for all slots
    slot_updates = []
    for _ in range(n_slots):
        slot_updates.append(gr.update(visible=False))  # group
        slot_updates.append(gr.update(value=None))  # image
        slot_updates.append(gr.update(value=""))  # markdown
        slot_updates.append(gr.update(value=None))  # plot
 
    if not files:
        status = "Please upload at least one image, then click **Predict**."
        return (status, *slot_updates)
 
    if MODEL is None:
        status = f"❌ Model could not be loaded: {MODEL_ERROR}"
        return (status, *slot_updates)
 
    files = files[:n_slots]
    valid_images, valid_names, errors = [], [], []
 
    for f in files:
        img, result = load_and_validate_image(f)
        if img is None:
            errors.append(result)
        else:
            valid_images.append(img)
            valid_names.append(result)
 
    status_lines = []
    if len(files) > n_slots:
        status_lines.append(f"ℹ️ Only the first {n_slots} images are shown at once.")
    if errors:
        status_lines.extend(errors)
 
    if not valid_images:
        status_lines.insert(0, "❌ None of the uploaded files could be read as images.")
        return ("\n\n".join(status_lines), *slot_updates)
 
    all_probs = predict_batch(valid_images)
 
    status_lines.insert(
        0, f"✅ Predicted {len(valid_images)} image(s) successfully."
    )
 
    for i, (img, name, probs) in enumerate(zip(valid_images, valid_names, all_probs)):
        idx = int(np.argmax(probs))
        pred_class = CLASS_NAMES[idx]
        confidence = probs[idx] * 100
 
        md = (
            f"**{name}**\n\n"
            f"### 🩺 Prediction: {pred_class}\n"
            f"Confidence: **{confidence:.1f}%**\n\n"
            f"*{CLASS_INFO[pred_class]}*"
        )
        fig = make_bar_chart(probs, idx)
 
        base = i * 4
        slot_updates[base] = gr.update(visible=True)
        slot_updates[base + 1] = gr.update(value=img)
        slot_updates[base + 2] = gr.update(value=md)
        slot_updates[base + 3] = gr.update(value=fig)
 
    return ("\n\n".join(status_lines), *slot_updates)
 
 
def clear_all():
    n_slots = MAX_IMAGES
    slot_updates = []
    for _ in range(n_slots):
        slot_updates.append(gr.update(visible=False))
        slot_updates.append(gr.update(value=None))
        slot_updates.append(gr.update(value=""))
        slot_updates.append(gr.update(value=None))
    return (None, "", *slot_updates)
 
 
# --------------------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------------------
 
CUSTOM_CSS = """
#header-md h1 { margin-bottom: 0.2em; }
.result-card { border: 1px solid var(--border-color-primary); border-radius: 12px;
               padding: 12px; background: var(--block-background-fill); }
footer { visibility: hidden; }
"""
 
with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue"), css=CUSTOM_CSS,
               title="Oral Disease Classification") as demo:
 
    gr.Markdown(
        """
        # 🦷 Oral Disease Classification
        Upload one or more photos of teeth / oral tissue and this app will classify
        each image into one of **6 categories** using a fine-tuned **EfficientNetB0**
        model: *Calculus, Caries, Gingivitis, Hypodontia, Tooth Discoloration, Ulcers*.
 
        For each image you'll get the predicted condition, a confidence score, and the
        full probability distribution across all 6 classes.
 
    
        """,
        elem_id="header-md",
    )
 
    if MODEL_ERROR:
        gr.Markdown(f"### ❌ Model failed to load\n`{MODEL_ERROR}`")
 
    with gr.Row():
        with gr.Column(scale=3):
            file_input = gr.File(
                file_count="multiple",
                file_types=["image"],
                label="Upload image(s) — single or multiple",
            )
        with gr.Column(scale=1, min_width=160):
            predict_btn = gr.Button("🔍 Predict", variant="primary", size="lg")
            clear_btn = gr.Button("🗑️ Clear", size="lg")
 
    status_md = gr.Markdown()
 
    slot_components = []
    for i in range(MAX_IMAGES):
        with gr.Group(visible=False) as grp:
            with gr.Row(elem_classes="result-card"):
                with gr.Column(scale=1):
                    img_out = gr.Image(label=f"Image {i + 1}", height=260, interactive=False)
                with gr.Column(scale=1):
                    md_out = gr.Markdown()
                    plot_out = gr.Plot(label="Class probabilities")
        slot_components.extend([grp, img_out, md_out, plot_out])
 
    predict_btn.click(
        fn=run_prediction,
        inputs=[file_input],
        outputs=[status_md, *slot_components],
    )
    clear_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[file_input, status_md, *slot_components],
    )
 
if __name__ == "__main__":
    demo.queue().launch(share=True)