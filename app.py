#!/usr/bin/env python3
"""Streamlit app for web-attack detection from request or log-like text.

The app loads a fine-tuned text classifier - preferably from a Hub
repository id that the instructor fills in after upload, otherwise from
the local folder written by finetune.py - and returns a label with a
confidence percentage for pasted request or log-like text.

Streamlit Community Cloud settings (Advanced settings):
    Python version: 3.12
    pipeline() must use device="cpu" and
        model_kwargs={"low_cpu_mem_usage": False}
    HF_TOKEN belongs in Cloud secrets only, never in a public file.
"""

# from __future__ import annotations

from pathlib import Path

import streamlit as st
from transformers import pipeline

PATCH_NUMBER = "Patch v1"

# Instructor placeholder shown on the page in the student-ID position.
# Replace this with a real student ID only in a student submission.
STUDENT_ID = "Instructor"

# PLACEHOLDER - fill this with the Hub repository id after a real upload.
# Leave it blank (or leave the placeholder text) to use the local folder
# produced by finetune.py. Do not invent a Hub repository id.
HUB_MODEL_ID = ""

LOCAL_MODEL_DIR = Path(__file__).resolve().parent / "fine_tuned_model"

# Inputs longer than this many characters are rejected with a clear message.
MAX_INPUT_CHARS = 4000

# pipeline() settings required for Streamlit Community Cloud.
PIPELINE_SETTINGS = {
    "task": "text-classification",
    "device": "cpu",
    "model_kwargs": {"low_cpu_mem_usage": False},
    "truncation": True,
}

EXAMPLE_INPUTS = {
    "(type your own)": "",
    "Query string with a quoted OR clause": "product_id=1' OR 1=1 --&sort=name",
    "Path-like request fragment": "../../../../../../etc/passwd",
    "Ordinary catalogue request": "GET /catalog/products?category=shoes&page=2 HTTP/1.1",
}

DISPLAY_LABELS = {
    "payload": "payload",
    "benign": "benign",
    "LABEL_1": "payload",
    "LABEL_0": "benign",
    "1": "payload",
    "0": "benign",
}


def print_patch_number():
    """Print the clearly labelled submission version to the command window.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    print(PATCH_NUMBER)


def resolve_model_source(hub_model_id, local_model_dir):
    """Choose the Hub id if one was filled in, otherwise a local folder.

    Parameters
    ----------
    hub_model_id : str
        Hub repository id, or a blank / placeholder string.
    local_model_dir : Path
        Folder written by the fine-tune script.

    Returns
    -------
    dict
        Keys 'source' (the value passed to pipeline) and 'origin'
        ('hub' or 'local').

    Raises
    ------
    FileNotFoundError
        If no usable Hub id is set and the local folder is missing.
    """
    cleaned = (hub_model_id or "").strip()
    placeholder_marks = ("placeholder", "[", "your-hf", "your_hf")
    looks_like_placeholder = (not cleaned) or any(
        mark in cleaned.lower() for mark in placeholder_marks
    )
    if not looks_like_placeholder:
        return {"source": cleaned, "origin": "hub"}
    if local_model_dir.is_dir() and (local_model_dir / "config.json").is_file():
        return {"source": str(local_model_dir), "origin": "local"}
    raise FileNotFoundError(
        "No fine-tuned model is available. Run finetune.py to create the "
        "local folder '{0}', or replace the Hub placeholder in app.py "
        "with a real repository id after upload.".format(local_model_dir)
    )


@st.cache_resource
def load_classifier(source):
    """Load the fine-tuned classifier with the required CPU pipeline settings.

    Parameters
    ----------
    source : str
        Hub repository id or a local folder path.

    Returns
    -------
    transformers.Pipeline
        A text-classification pipeline bound to CPU.

    Raises
    ------
    Exception
        Any model-loading error is propagated to the caller, which
        presents it in the page without crashing the app.
    """
    return pipeline(
        PIPELINE_SETTINGS["task"],
        model=source,
        device=PIPELINE_SETTINGS["device"],
        model_kwargs=PIPELINE_SETTINGS["model_kwargs"],
        truncation=PIPELINE_SETTINGS["truncation"],
    )


def validate_input(text, max_chars):
    """Check pasted text for empty and over-long input.

    Parameters
    ----------
    text : str
        Raw text from the page.
    max_chars : int
        Maximum accepted length in characters.

    Returns
    -------
    dict
        'ok' is True when the text can be classified. When 'ok' is False,
        'message' explains the problem to the user.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return {
            "ok": False,
            "message": (
                "Please paste a request line, query string, URL path or "
                "log entry before classifying."
            ),
            "text": "",
        }
    if len(cleaned) > max_chars:
        return {
            "ok": False,
            "message": (
                "This input is {0} characters long, which is over the "
                "{1}-character limit. Please paste a shorter request or "
                "log excerpt."
            ).format(len(cleaned), max_chars),
            "text": "",
        }
    return {"ok": True, "message": "", "text": cleaned}


def normalise_label(raw_label):
    """Map a pipeline label to the assignment names payload or benign.

    Parameters
    ----------
    raw_label : str
        Label string returned by the pipeline or model config.

    Returns
    -------
    str
        'payload' or 'benign', or the original string if it cannot be mapped.
    """
    key = str(raw_label).strip()
    if key in DISPLAY_LABELS:
        return DISPLAY_LABELS[key]
    lowered = key.lower()
    if "payload" in lowered or "attack" in lowered or "threat" in lowered or "malicious" in lowered:
        return "payload"
    if "benign" in lowered or "safe" in lowered or "normal" in lowered:
        return "benign"
    return key


def classify_text(classifier, text):
    """Return a human-readable label and confidence percentage.

    Parameters
    ----------
    classifier : transformers.Pipeline
        Fine-tuned text-classification pipeline.
    text : str
        Validated request or log-like text.

    Returns
    -------
    dict
        Keys 'label' and 'confidence_pct' (a percentage in 0-100).
    """
    prediction = classifier(text)[0]
    label = normalise_label(prediction["label"])
    confidence_pct = float(prediction["score"]) * 100.0
    return {"label": label, "confidence_pct": confidence_pct}


def format_result(result):
    """Build a short, human-readable result message.

    Parameters
    ----------
    result : dict
        Output of classify_text.

    Returns
    -------
    str
        One or two sentences a non-technical reader can act on.
    """
    return (
        "Predicted label: {0}. Confidence: {1:.1f}%.".format(
            result["label"], result["confidence_pct"]
        )
    )


def render_model_source(origin, source):
    """Show where the loaded fine-tuned model came from.

    Parameters
    ----------
    origin : str
        'hub' or 'local', describing where the model was loaded from.
    source : str
        Hub id or local path actually used.

    Returns
    -------
    None
    """
    st.sidebar.caption("Model source ({0}): {1}".format(origin, source))


def main():
    """Build the Streamlit page and handle classify requests.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    print_patch_number()
    st.set_page_config(page_title="Web-attack detection", layout="centered")
    st.title("Web-attack detection from request or log-like text")
    st.markdown("**Student ID:** {0}".format(STUDENT_ID))
    st.caption("Instructor placeholder for the student ID required on the page.")
    st.warning(
        "This application is a teaching prototype, not a production security control."
    )
    st.write(
        "Paste an HTTP request line, a query string, a URL path or a log "
        "entry. The app returns a predicted label (payload or benign) and "
        "a confidence score as a percentage."
    )

    example_key = st.selectbox("Example input", list(EXAMPLE_INPUTS.keys()))
    default_text = EXAMPLE_INPUTS[example_key]
    text = st.text_area("Request or log-like text", value=default_text, height=160)

    st.sidebar.markdown("**Student ID:** {0}".format(STUDENT_ID))
    st.sidebar.caption(
        "The value above is an instructor placeholder, not a student ID."
    )
    st.sidebar.info(
        "This application is a teaching prototype, not a production security control."
    )

    clicked = st.button("Classify", type="primary")
    if not clicked:
        return

    checked = validate_input(text, MAX_INPUT_CHARS)
    if not checked["ok"]:
        st.error(checked["message"])
        return

    try:
        source_info = resolve_model_source(HUB_MODEL_ID, LOCAL_MODEL_DIR)
        classifier = load_classifier(source_info["source"])
    except FileNotFoundError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(
            "The fine-tuned model could not be loaded. "
            "Check that finetune.py has been run, or that the Hub "
            "placeholder has been replaced with a real repository id. "
            "Technical detail: {0}".format(exc)
        )
        return

    render_model_source(source_info["origin"], source_info["source"])

    try:
        result = classify_text(classifier, checked["text"])
    except Exception as exc:
        st.error(
            "Classification failed for this input. "
            "Technical detail: {0}".format(exc)
        )
        return

    st.subheader("Result")
    st.success(format_result(result))
    st.write("**Label:** {0}".format(result["label"]))
    st.write("**Confidence:** {0:.1f}%".format(result["confidence_pct"]))


if __name__ == "__main__":
    main()
