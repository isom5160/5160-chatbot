"""Streamlit application for ISOM5160 Homework 3 — web-attack detection.

The app loads a fine-tuned model from the Hugging Face Hub and classifies
request or log-like text as a likely attack payload or a benign request.
It is a teaching prototype, not a production security control.

Run locally:   streamlit run app.py
Deploy:        Streamlit Community Cloud, Python 3.12, HF_TOKEN in secrets.

Patch v1.0 · ISOM5160 Homework 3 suggested answer · Instructor and TA use only.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import streamlit as st
from transformers import pipeline

PATCH = "Patch v1.0"
STUDENT_ID = "STUDENT_ID"  # TODO: replace with your own student ID

# TODO: replace with your own Hub repository (or set the MODEL_ID environment variable).
MODEL_ID = os.environ.get("MODEL_ID", "YOUR-HF-USERNAME/isom5160-web-attack-distilbert")

MAX_INPUT_CHARS = 4000
MAX_TOKENS = 512  # DistilBERT's position limit; longer text is truncated by the tokenizer
LOW_CONFIDENCE = 0.60

DISPLAY_NAMES = {
    "payload": "Payload (likely attack)",
    "benign": "Benign (likely normal)",
}
NEXT_STEPS = {
    "payload": (
        "Treat this request as suspicious: review it before allowing it through, "
        "and check the source against your normal access rules."
    ),
    "benign": (
        "No attack pattern was detected. This is not a guarantee that the request is safe; "
        "keep the usual controls in place."
    ),
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)


def get_hf_token() -> str | None:
    """Return the Hugging Face token from Streamlit secrets or the environment.

    On Streamlit Community Cloud the token must live in the app's secrets
    (``HF_TOKEN = "hf_..."``), never in a public file.
    """
    try:
        token = st.secrets.get("HF_TOKEN")
    except Exception:  # no secrets file configured (e.g. local run)
        token = None
    return token or os.environ.get("HF_TOKEN")


def load_classifier(model_id: str) -> Any:
    """Load the fine-tuned Hub model as a CPU text-classification pipeline."""
    token = get_hf_token()
    if not token and "/" in model_id and not os.path.isdir(model_id):
        raise RuntimeError(
            "HF_TOKEN is not configured. Add it to Streamlit secrets or the environment."
        )
    LOGGER.info("Loading model %s on CPU", model_id)
    # Table 5 settings: CPU only, and low_cpu_mem_usage switched off for the free tier.
    return pipeline(
        "text-classification",
        model=model_id,
        token=token,
        device="cpu",
        model_kwargs={"low_cpu_mem_usage": False},
        top_k=None,  # return every class score so the app can show both probabilities
        truncation=True,
        max_length=MAX_TOKENS,
    )


@st.cache_resource(show_spinner="Loading the fine-tuned model ...")
def cached_classifier(model_id: str) -> Any:
    """Cache the pipeline so the model is loaded once per app session."""
    return load_classifier(model_id)


def classify_text(classifier: Any, raw_text: str) -> dict[str, Any]:
    """Classify one piece of text and return a presentation-ready result.

    Parameters
    ----------
    classifier:
        A Hugging Face text-classification pipeline.
    raw_text:
        Text pasted by the user; may be empty or longer than ``MAX_INPUT_CHARS``.

    Returns
    -------
    dict
        ``label``, ``display``, ``confidence``, ``scores`` (label -> probability),
        ``truncated`` and ``characters``.

    Raises
    ------
    ValueError
        If the text is empty.
    RuntimeError
        If the model returns no scores.
    """
    text = raw_text.strip()
    if not text:
        raise ValueError("Enter a request line, query string, URL path or log entry first.")

    truncated = len(text) > MAX_INPUT_CHARS
    if truncated:
        text = text[:MAX_INPUT_CHARS]

    raw_scores = classifier(text)
    if isinstance(raw_scores, dict):  # single-label pipeline output
        raw_scores = [raw_scores]
    elif raw_scores and isinstance(raw_scores[0], list):  # one input, all labels
        raw_scores = raw_scores[0]

    scores: dict[str, float] = {}
    for item in raw_scores:
        scores[str(item["label"]).strip().lower()] = float(item["score"])
    if not scores:
        raise RuntimeError("The model returned no label scores.")

    top_label = max(scores, key=scores.get)
    return {
        "label": top_label,
        "display": DISPLAY_NAMES.get(top_label, top_label.title()),
        "confidence": scores[top_label],
        "scores": scores,
        "truncated": truncated,
        "characters": len(text),
    }


def render_result(result: dict[str, Any]) -> None:
    """Show the prediction, confidence and class probabilities to the user."""
    label = result["label"]
    confidence = result["confidence"]

    if label == "payload":
        st.error(f"**{result['display']}**")
    else:
        st.success(f"**{result['display']}**")

    left, right = st.columns(2)
    left.metric("Predicted label", result["display"].split(" (")[0])
    right.metric("Confidence", f"{confidence:.1%}")
    st.progress(min(max(confidence, 0.0), 1.0))

    st.caption(
        "Confidence is the model's score for the label shown. "
        "A score near 50% means the model is unsure."
    )
    if confidence < LOW_CONFIDENCE:
        st.warning("Low confidence — review this request manually before acting on the result.")

    if result["truncated"]:
        st.warning(
            f"The input was longer than {MAX_INPUT_CHARS:,} characters and was truncated "
            "before classification."
        )

    with st.expander("Class probabilities"):
        rows = [
            {"Label": DISPLAY_NAMES.get(name, name.title()), "Probability": f"{score:.1%}"}
            for name, score in sorted(result["scores"].items(), key=lambda pair: -pair[1])
        ]
        st.table(rows)

    st.markdown("**What to do next**")
    st.write(NEXT_STEPS.get(label, "Review the result before acting on it."))


def main() -> None:
    """Build the page and handle the user's input."""
    print(f"[{PATCH}] ISOM5160 web-attack detector — student {STUDENT_ID} — model {MODEL_ID}")

    # --- 1) Page header: student ID, patch number and the teaching-prototype note ---
    st.set_page_config(page_title="Web Attack Detector — ISOM5160", layout="centered")

    st.title("Web Attack Detector")
    st.caption(f"ISOM5160 Homework 3 · Student ID: {STUDENT_ID} · {PATCH}")
    st.info("Teaching prototype — not a production security control.")

    with st.sidebar:
        st.header("About")
        st.write(
            "This app classifies request or log-like text as a likely **attack payload** "
            "or a **benign request**, using a transformer fine-tuned on "
            "`YangYang-Research/web-attack-detection`."
        )
        st.write(f"**Model:** `{MODEL_ID}`")
        st.write(f"**Patch:** {PATCH}")
        st.write(f"**Student ID:** {STUDENT_ID}")
        st.caption("Labels: 1 = payload, 0 = benign, as defined on the dataset card.")

    # --- 2) Load the fine-tuned model from the Hub (CPU, cached after the first load) ---
    try:
        classifier = cached_classifier(MODEL_ID)
    except Exception as exc:  # model missing, token missing, network failure
        LOGGER.exception("Model loading failed")
        st.error(
            "The fine-tuned model could not be loaded. Check that the Hub repository exists, "
            "that MODEL_ID is correct, and that HF_TOKEN is set in Streamlit secrets."
        )
        st.caption(f"Details: {type(exc).__name__}: {exc}")
        st.stop()

    # --- 3) Collect the text to classify ---
    text = st.text_area(
        "Paste a request line, query string, URL path or log entry",
        height=180,
        max_chars=MAX_INPUT_CHARS,
        placeholder="GET /search?q=1%27+OR+%271%27%3D%271 HTTP/1.1",
        help=f"Up to {MAX_INPUT_CHARS:,} characters. Longer input is truncated.",
    )

    # --- 4) Classify and show the label with its confidence ---
    if st.button("Classify", type="primary"):
        try:
            result = classify_text(classifier, text)
        except ValueError as exc:
            st.warning(str(exc))
        except Exception:
            LOGGER.exception("Classification failed")
            st.error("Classification failed. Please try again with a shorter or simpler input.")
        else:
            render_result(result)

    st.divider()
    st.caption(
        f"{PATCH} · Teaching prototype for ISOM5160 Homework 3 · "
        "Results are indicative and must be reviewed by a human."
    )


if __name__ == "__main__":
    main()
