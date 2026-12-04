"""Streamlit application for ISOM5160 Homework 3 — web-attack detection.

The app has two tabs:

1. **Classify a request** — loads a fine-tuned model from the Hugging Face Hub and
   classifies request or log-like text as a likely attack payload or a benign request.
2. **TA benchmark** — lets the Teaching Assistant paste any student's Hub model and
   score it on 50 payload and 50 benign rows drawn from the dataset.

It is a teaching prototype, not a production security control.

Run locally:   streamlit run app.py
Deploy:        Streamlit Community Cloud, Python 3.12, HF_TOKEN in secrets.

Patch v1.2 · ISOM5160 Homework 3 suggested answer · Instructor and TA use only.
"""

from __future__ import annotations

import logging
import os
import random
import re
from typing import Any
from urllib.parse import urlparse

import requests
import streamlit as st
from transformers import pipeline

PATCH = "Patch v1.2"
STUDENT_ID = "STUDENT_ID"  # TODO: replace with your own student ID

# The baseline is a starting point, not a trained detector: its classification head
# is random, so its predictions are meaningless. It is here only so the page can be
# previewed before the fine-tuned model is on the Hub.
BASELINE_MODEL = "distilbert/distilbert-base-uncased"
USE_BASELINE_MODEL = True  # TODO: set to False before submitting

# TODO: replace with your own Hub repository (or set the MODEL_ID environment variable).
FINE_TUNED_MODEL_ID = os.environ.get(
    "MODEL_ID", "YOUR-HF-USERNAME/isom5160-web-attack-distilbert"
)
MODEL_ID = BASELINE_MODEL if USE_BASELINE_MODEL else FINE_TUNED_MODEL_ID

MAX_INPUT_CHARS = 4000
MAX_TOKENS = 512  # DistilBERT's position limit; longer text is truncated by the tokenizer
LOW_CONFIDENCE = 0.60

# TA benchmark settings.
DATASET_ID = "YangYang-Research/web-attack-detection"
ROWS_API = "https://datasets-server.huggingface.co/rows"
SAMPLE_PER_CLASS = 50
DEFAULT_SEED = 2026
MODEL_ID_PATTERN = re.compile(r"^[\w.-]+/[\w.-]+$")

DISPLAY_NAMES = {
    "payload": "Payload (likely attack)",
    "benign": "Benign (likely normal)",
}
# A baseline model without a trained head reports LABEL_0/LABEL_1; map those to
# the dataset's names so the page stays readable in demo mode.
LABEL_ALIASES = {"label_0": "benign", "label_1": "payload"}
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
    """Load a Hub model as a CPU text-classification pipeline."""
    token = get_hf_token()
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


@st.cache_resource(show_spinner="Loading the model ...", max_entries=2)
def cached_classifier(model_id: str) -> Any:
    """Cache up to two pipelines (student model + TA model) to limit memory use."""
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
        name = str(item["label"]).strip().lower()
        scores[LABEL_ALIASES.get(name, name)] = float(item["score"])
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


def parse_model_id(text: str) -> str:
    """Turn a Hub id or link into ``username/repository``.

    Accepts ``student/model``, ``https://huggingface.co/student/model`` and longer
    links such as ``.../student/model/tree/main``.

    Raises
    ------
    ValueError
        If the text is empty or does not contain a valid repository id.
    """
    value = text.strip()
    if not value:
        raise ValueError("Paste the student's model id or Hub link first.")
    if "huggingface.co" in value:
        url = value if "://" in value else f"https://{value}"
        parts = [part for part in urlparse(url).path.split("/") if part]
        if parts and parts[0] in {"models", "datasets", "spaces"}:
            parts = parts[1:]
        value = "/".join(parts[:2])
    if not MODEL_ID_PATTERN.match(value):
        raise ValueError("Use a Hub id such as 'student-name/model-name' or its full link.")
    return value


def fetch_benchmark_rows(per_class: int, seed: int) -> list[dict[str, Any]]:
    """Draw an equal number of payload and benign rows from the Hub dataset.

    The rows come from the Hugging Face datasets-server API, so the app does not
    download the full 162 MB file. Random chunk offsets are drawn with ``seed``, which
    makes the sample reproducible: the same seed returns the same 100 rows.
    """
    rng = random.Random(seed)
    counts = {0: 0, 1: 0}
    rows: list[dict[str, Any]] = []
    params = {"dataset": DATASET_ID, "config": "default", "split": "train"}

    with requests.Session() as session:
        first = session.get(ROWS_API, params={**params, "offset": 0, "length": 1}, timeout=30)
        first.raise_for_status()
        total = int(first.json()["num_rows_total"])

        for _ in range(60):
            if all(count >= per_class for count in counts.values()):
                break
            offset = rng.randrange(0, max(1, total - 100))
            response = session.get(
                ROWS_API, params={**params, "offset": offset, "length": 100}, timeout=30
            )
            response.raise_for_status()
            for item in response.json()["rows"]:
                label = int(item["row"]["Label"])
                if label in counts and counts[label] < per_class:
                    rows.append({"text": item["row"]["Sentence"], "label": label})
                    counts[label] += 1

    if any(count < per_class for count in counts.values()):
        raise RuntimeError("The dataset API returned too few rows; try again or change the seed.")
    rng.shuffle(rows)
    return rows


def predict_batch(classifier: Any, texts: list[str], batch_size: int = 8) -> list[tuple[str, float]]:
    """Predict a batch of texts and return one ``(label, confidence)`` pair per text."""
    outputs = classifier(texts, batch_size=batch_size, truncation=True, max_length=MAX_TOKENS)
    predictions: list[tuple[str, float]] = []
    for item in outputs:
        scores = item if isinstance(item, list) else [item]
        best = max(scores, key=lambda entry: entry["score"])
        name = str(best["label"]).strip().lower()
        predictions.append((LABEL_ALIASES.get(name, name), float(best["score"])))
    return predictions


def run_benchmark(
    classifier: Any, model_id: str, rows: list[dict[str, Any]], seed: int
) -> dict[str, Any]:
    """Score a model on the sampled rows and return accuracy and confusion counts."""
    predictions = predict_batch(classifier, [row["text"] for row in rows])
    correct = tn = fp = fn = tp = 0
    errors: list[dict[str, Any]] = []

    for row, (label, confidence) in zip(rows, predictions):
        predicted = 1 if label == "payload" else 0
        actual = int(row["label"])
        correct += predicted == actual
        if actual == 0 and predicted == 0:
            tn += 1
        elif actual == 0 and predicted == 1:
            fp += 1
        elif actual == 1 and predicted == 0:
            fn += 1
        else:
            tp += 1
        if predicted != actual:
            errors.append(
                {
                    "Text": row["text"][:120].replace("\n", " "),
                    "True label": DISPLAY_NAMES["payload" if actual else "benign"],
                    "Predicted": DISPLAY_NAMES["payload" if predicted else "benign"],
                    "Confidence": f"{confidence:.1%}",
                }
            )

    total = len(rows)
    return {
        "model_id": model_id,
        "seed": seed,
        "rows": total,
        "accuracy": correct / total,
        "correct": correct,
        "incorrect": total - correct,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "errors": errors,
    }


def render_benchmark(result: dict[str, Any]) -> None:
    """Show the accuracy, correct/incorrect counts and the confusion matrix."""
    st.markdown(
        f"**Model:** `{result['model_id']}` · **Seed:** {result['seed']} · "
        f"**Rows:** {result['rows']} (50 payload / 50 benign)"
    )
    accuracy_col, correct_col, incorrect_col = st.columns(3)
    accuracy_col.metric("Overall accuracy", f"{result['accuracy']:.1%}")
    correct_col.metric("Correct", f"{result['correct']} / {result['rows']}")
    incorrect_col.metric("Incorrect", f"{result['incorrect']} / {result['rows']}")

    st.table(
        [
            {"Actual": "Benign", "Predicted benign": result["tn"], "Predicted payload": result["fp"]},
            {"Actual": "Payload", "Predicted benign": result["fn"], "Predicted payload": result["tp"]},
        ]
    )

    if result["errors"]:
        with st.expander(f"Misclassified rows ({len(result['errors'])})"):
            st.table(result["errors"][:10])
    else:
        st.success("No misclassified rows in this sample.")


def render_ta_panel() -> None:
    """Let the TA test any student model on a reproducible 50/50 sample."""
    st.subheader("TA benchmark")
    st.caption(
        "Paste the student's fine-tuned model id or Hub link. The app draws 50 payload "
        "and 50 benign rows from the dataset, runs them through that model and reports "
        "the accuracy. Keep the seed unchanged so every student is scored on the same rows."
    )

    model_text = st.text_input(
        "Student model (Hub id or link)",
        placeholder="student-name/isom5160-web-attack-distilbert",
        key="ta_model",
    )
    seed = st.number_input(
        "Sample seed", min_value=0, value=DEFAULT_SEED, step=1, key="ta_seed"
    )

    if st.button("Run 100-row benchmark", type="primary", key="ta_run"):
        try:
            model_id = parse_model_id(model_text)
        except ValueError as exc:
            st.warning(str(exc))
            return
        try:
            classifier = cached_classifier(model_id)
            with st.spinner("Drawing 50 payload and 50 benign rows ..."):
                rows = fetch_benchmark_rows(SAMPLE_PER_CLASS, int(seed))
            with st.spinner("Testing 100 rows on CPU ..."):
                result = run_benchmark(classifier, model_id, rows, int(seed))
        except Exception as exc:  # bad link, gated repo, network failure
            LOGGER.exception("TA benchmark failed")
            st.error("The benchmark could not run. Check the model link and try again.")
            st.caption(f"Details: {type(exc).__name__}: {exc}")
            return
        st.session_state["ta_result"] = result

    result = st.session_state.get("ta_result")
    if result:
        render_benchmark(result)


def main() -> None:
    """Build the page and handle the user's input."""
    print(f"[{PATCH}] ISOM5160 web-attack detector — student {STUDENT_ID} — model {MODEL_ID}")

    # --- 1) Page header: student ID, patch number and the teaching-prototype note ---
    st.set_page_config(page_title="Web Attack Detector — ISOM5160", layout="centered")

    st.title("Web Attack Detector")
    st.caption(f"ISOM5160 Homework 3 · Student ID: {STUDENT_ID} · {PATCH}")
    st.info("Teaching prototype — not a production security control.")

    # Demo mode is deliberately loud: neither the student nor the TA should mistake
    # baseline output for a fine-tuned result.
    if USE_BASELINE_MODEL:
        st.warning(
            "**Demo mode — baseline model.** `distilbert-base-uncased` has not been "
            "fine-tuned for this task, so its predictions are not meaningful. Set "
            "`USE_BASELINE_MODEL = False` and `MODEL_ID` to your fine-tuned Hub "
            "repository before submitting."
        )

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
        st.divider()
        if USE_BASELINE_MODEL:
            st.error(
                "**TA check:** this app is running the baseline, not a fine-tuned model. "
                "Do not mark it until `MODEL_ID` points to the student's own Hub repository."
            )
        else:
            st.success("**TA check:** model loaded from the configured Hub repository.")
        st.caption("Use the **TA benchmark** tab to score any student model on 100 rows.")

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

    tab_classify, tab_ta = st.tabs(["Classify a request", "TA benchmark"])

    with tab_classify:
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

    with tab_ta:
        render_ta_panel()

    st.divider()
    st.caption(
        f"{PATCH} · Teaching prototype for ISOM5160 Homework 3 · "
        "Results are indicative and must be reviewed by a human."
    )


if __name__ == "__main__":
    main()
