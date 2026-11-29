#!/usr/bin/env python3
"""
demo — Phishing website screenshot classifier (Streamlit Community Cloud)

Upload a webpage screenshot. The app runs an image classifier and shows
a label plus a confidence score.

This starter loads a public Vision Transformer as a placeholder so you can
test the app layout before training. After you fine-tune, point the model
name at your own classifier (see the TODO comments below).

Safety: human review required; model output is not proof that a site is
malicious or legitimate.
"""

import streamlit as st
from PIL import Image
from transformers import pipeline

# TODO: After you finish fine-tuning, set FINETUNED_MODEL to the local
# folder or Hugging Face Hub id of YOUR fine-tuned image classifier.
# Leave it as None only while you test the app layout.
#
# Examples after training:
#   FINETUNED_MODEL = "./phishing_screenshot_model"
#   FINETUNED_MODEL = "your-username/phishing-screenshot-classifier"
#
# The default BASE_MODEL is google/vit-base-patch16-224. That checkpoint
# predicts ImageNet labels, not phishing versus legitimate, so its scores
# are for wiring the app only.
FINETUNED_MODEL = None
BASE_MODEL = "google/vit-base-patch16-224"
MODEL_NAME = FINETUNED_MODEL or BASE_MODEL


@st.cache_resource
def load_classifier(model_name):
    try:
        classifier = pipeline(
            "image-classification",
            model=model_name,
            device="cpu",
            model_kwargs={"low_cpu_mem_usage": False},
        )
        return classifier
    except Exception as exc:
        raise RuntimeError(
            f"Could not load the image classifier ({model_name}): {exc}"
        ) from exc


def open_uploaded_image(uploaded_file):
    try:
        image = Image.open(uploaded_file).convert("RGB")
        return image
    except Exception as exc:
        raise RuntimeError(f"Could not read that image: {exc}") from exc


def predict_image(classifier, image):
    try:
        results = classifier(image)
        if not results:
            raise RuntimeError("The classifier returned no scores.")
        top = results[0]
        label = str(top.get("label", "unknown"))
        score = float(top.get("score", 0.0))
        return label, score
    except Exception as exc:
        raise RuntimeError(f"Prediction failed: {exc}") from exc


def main():
    st.set_page_config(
        page_title="demo — Phishing website screenshot classifier",
        layout="centered",
    )
    st.title("demo — Phishing website screenshot classifier")
    st.caption(
        "Upload a webpage screenshot. The app shows a label and confidence. "
        "Human review required."
    )

    if FINETUNED_MODEL is None:
        st.warning(
            "This starter is still using the placeholder model "
            f"`{BASE_MODEL}` (ImageNet labels, not phishing versus "
            "legitimate). After you fine-tune, set FINETUNED_MODEL in "
            "app.py to your own model."
        )

    uploaded = st.file_uploader(
        "Webpage screenshot",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=False,
    )

    if uploaded is None:
        return

    try:
        image = open_uploaded_image(uploaded)
    except RuntimeError as exc:
        st.error(str(exc))
        return

    st.image(image, caption="Uploaded screenshot", use_container_width=True)

    if st.button("Classify", type="primary"):
        with st.spinner("Loading model / classifying…"):
            try:
                classifier = load_classifier(MODEL_NAME)
                label, score = predict_image(classifier, image)
            except RuntimeError as exc:
                st.error(str(exc))
                return
        st.subheader("Result")
        st.write(f"**Label:** {label}")
        st.write(f"**Confidence:** {score:.4f}")
        st.info(
            "Model output is a score only. Always have a human review the page."
        )


if __name__ == "__main__":
    main()
