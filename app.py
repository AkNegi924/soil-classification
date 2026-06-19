"""
Simplified Gradio app for Soil Classification with LIME explainability only.
Removed Grad-CAM and SmoothGrad functionality.

Usage: python soil_efficientnetb0_gradio.py --model_path <path> --class_names <path>
"""

import argparse
import os
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
import cv2
import pickle
import warnings

warnings.filterwarnings("ignore")

# Explainability packages (optional)
try:
    from lime import lime_image
    from skimage.segmentation import mark_boundaries
    LIME_AVAILABLE = True
except Exception:
    LIME_AVAILABLE = False

# Gradio
import gradio as gr


# -------------------------------
# Utilities
# -------------------------------

def load_class_names(pkl_path):
    """Load class names from metadata.pkl or simple json/text file."""
    p = Path(pkl_path)
    if not p.exists():
        raise FileNotFoundError(f"Class names file not found: {p}")
    with open(p, "rb") as f:
        data = pickle.load(f)
    # metadata could be dict with 'class_names' key
    if isinstance(data, dict) and "class_names" in data:
        return data["class_names"]
    # otherwise try simple list
    if isinstance(data, list):
        return data
    raise ValueError("Unsupported metadata.pkl format")


def build_efficientnetb0(input_shape=(224, 224, 3), num_classes=None, weights_path=None):
    """Build EfficientNetB0. If weights_path is provided, load weights."""
    base = EfficientNetB0(include_top=False, weights="imagenet", input_shape=input_shape)
    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    if num_classes is None:
        outputs = layers.Dense(7, activation="softmax", name="predictions")(x)
    else:
        outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    
    model = keras.Model(inputs=base.input, outputs=outputs, name="EfficientNetB0_for_Soil")

    if weights_path:
        # Try loading a full model first, then fallback to weights
        try:
            model = keras.models.load_model(weights_path)
            print(f"Loaded full model from {weights_path}")
            return model
        except Exception:
            try:
                model.load_weights(weights_path)
                print(f"Loaded weights into model from {weights_path}")
            except Exception as e:
                print(f"Warning: failed to load weights from {weights_path}: {e}")
    return model


# -------------------------------
# Preprocessing & helpers
# -------------------------------

def preprocess_for_model(img, target_size=(224, 224)):
    """Accepts RGB image (H,W,3) uint8 -> returns preprocessed float32 tensor batch (1,H,W,3)"""
    img_resized = cv2.resize(img, target_size)
    img_arr = tf.keras.applications.efficientnet.preprocess_input(img_resized.astype(np.float32))
    return np.expand_dims(img_arr, axis=0)


def decode_predictions(probs, class_names, top_k=5):
    probs = np.asarray(probs).reshape(-1)
    idxs = probs.argsort()[::-1][:top_k]
    return [(class_names[i], float(probs[i])) for i in idxs]


# -------------------------------
# LIME Explanation wrapper
# -------------------------------

def lime_explain(img, model, class_names, top_labels=3, num_samples=1000):
    if not LIME_AVAILABLE:
        return None, "LIME not installed. Install via `pip install lime`"

    explainer = lime_image.LimeImageExplainer()

    def predict_fn(x):
        x_proc = np.array([
            tf.keras.applications.efficientnet.preprocess_input(
                cv2.resize(im, (224, 224)).astype(np.float32)
            ) for im in x
        ])
        preds = model.predict(x_proc, verbose=0)
        return preds

    explanation = explainer.explain_instance(
        np.array(img),
        predict_fn,
        top_labels=top_labels,
        hide_color=0,
        num_samples=num_samples,
    )
    # get image and mask for the top predicted label
    top_label = explanation.top_labels[0]
    temp, mask = explanation.get_image_and_mask(
        top_label, positive_only=True, num_features=5, hide_rest=False
    )
    # mark boundaries
    vis = mark_boundaries(temp / 255.0, mask)
    vis_uint8 = np.uint8(vis * 255)
    return vis_uint8, None


# -------------------------------
# Farmer-friendly textual explanation
# -------------------------------

def generate_text_explanation(orig_img, top_preds):
    """Craft a simple textual explanation with top prediction and alternatives."""
    label, prob = top_preds[0]
    
    # Simple color analysis of the whole image
    mean_color = orig_img.mean(axis=(0, 1)).astype(int)
    r, g, b = mean_color
    
    color_word = "brownish"
    if r > 150 and g > 120 and b < 100:
        color_word = "yellow-brown"
    elif r > 150 and g < 100 and b < 100:
        color_word = "reddish"
    elif b > r and b > g:
        color_word = "bluish/gray"

    text = (
        f"Prediction: {label} ({prob*100:.1f}% confidence).\n\n"
        f"The soil appears to have a {color_word} coloration, which is consistent with {label} characteristics.\n\n"
        f"Top alternative classes:\n"
    )
    
    for i, (class_name, class_prob) in enumerate(top_preds[1:4], 2):
        text += f"  {i}. {class_name} ({class_prob*100:.1f}%)\n"
    
    text += "\nNote: If prediction looks incorrect, try taking a photo from a different angle or lighting, or upload multiple samples."
    
    return text


# -------------------------------
# Gradio interface builder
# -------------------------------

def build_app(model, class_names):
    
    def inference_fn(inp_img):
        # input: PIL Image or numpy array in uint8 RGB
        if isinstance(inp_img, (np.ndarray,)):
            orig = inp_img.copy()
        else:
            orig = np.array(inp_img.convert("RGB"))
        
        proc = preprocess_for_model(orig)
        preds = model.predict(proc, verbose=0)[0]
        top_preds = decode_predictions(preds, class_names, top_k=5)

        # LIME (optional)
        lime_vis = None
        lime_msg = None
        if LIME_AVAILABLE:
            try:
                lime_vis, lime_err = lime_explain(
                    orig, model, class_names, top_labels=3, num_samples=500
                )
                if lime_err:
                    lime_msg = lime_err
            except Exception as e:
                lime_msg = str(e)
                print(f"Warning: LIME failed. {e}")

        # textual explanation
        text_expl = generate_text_explanation(orig, top_preds)

        # outputs: predicted label, top_probs dict, lime image, text
        top_dict = {n: p for n, p in top_preds}
        return (
            top_preds[0][0],
            top_dict,
            lime_vis if lime_vis is not None else None,
            text_expl,
        )

    # Gradio components
    inputs = gr.Image(type="numpy", label="Upload Soil Image (RGB)")
    outputs = [
        gr.Label(num_top_classes=1, label="Predicted Class (Top-1)"),
        gr.JSON(label="Top-k Probabilities"),
        gr.Image(type="numpy", label="LIME Explanation (if available)"),
        gr.Textbox(label="Farmer-friendly Explanation", lines=8),
    ]

    title = "Soil Type Classifier — EfficientNetB0 (Explainable)"
    description = (
        "Upload a soil image. This tool predicts the soil class and shows visual explanations using LIME, "
        "along with a farmer-friendly explanation. For high trust, check multiple images."
    )

    iface = gr.Interface(
        fn=inference_fn,
        inputs=inputs,
        outputs=outputs,
        title=title,
        description=description,
        allow_flagging="never",
        examples=None,
    )

    # Enable queue explicitly
    try:
        iface = iface.queue()
    except Exception:
        pass

    return iface


# -------------------------------
# CLI + Launch
# -------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        type=str,
        default="best_efficientnetb0.keras",
        help="Path to trained EfficientNetB0 model (.keras or saved model dir or weights)",
    )
    parser.add_argument(
        "--class_names",
        type=str,
        default="metadata.pkl",
        help="Path to metadata.pkl containing class_names",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    class_names = load_class_names(args.class_names)
    num_classes = len(class_names)
    print(f"Loaded {num_classes} classes")

    model = build_efficientnetb0(
        input_shape=(224, 224, 3), 
        num_classes=num_classes, 
        weights_path=args.model_path
    )
    print(model.summary())

    iface = build_app(model, class_names)

    print("Launching Gradio app...")
    iface.launch(server_name=args.host, server_port=args.port, share=False)


if __name__ == "__main__":
    main()