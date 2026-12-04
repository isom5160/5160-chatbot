#!/usr/bin/env python3
"""
demo — URL risk flags (Streamlit Community Cloud)

Hybrid: rule flags + optional base DistilBERT score (unfinetuned).
Safety: human review required; model output is not proof of compromise.
"""

import re
from urllib.parse import urlparse

import streamlit as st
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "isom5160/phishing_finetuned_toy"

DEMO_URLS = [
    "https://www.hkust.edu.hk/admissions",
    "http://192.168.1.20/login",
    "http://secure-paypa1-login.example.tk/update?user=admin",
    "https://bit.ly/abc123@evil.example/path",
]


def rule_flags(url):
    flags = []
    try:
        parsed = urlparse(url if "://" in url else "http://" + url)
    except Exception:
        return ["unparseable_url"]
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host or ""):
        flags.append("ip_address_as_host")
    if "@" in url:
        flags.append("at_sign_in_url")
    if host.count("-") >= 3:
        flags.append("many_hyphens_in_host")
    if len(url) > 75:
        flags.append("very_long_url")
    if host.endswith((".tk", ".ga", ".ml", ".cf", ".gq")):
        flags.append("risky_tld")
    if re.search(r"(login|verify|secure|update|account).*\.(tk|top|xyz)", host):
        flags.append("credential_theme_on_odd_tld")
    if path.count("//") >= 1:
        flags.append("odd_path_slashes")
    return flags


@st.cache_resource
def load_model():
    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.to(device)
    model.eval()
    return tokenizer, model


def model_score(url, tokenizer, model):
    inputs = tokenizer(url, return_tensors="pt", truncation=True, max_length=128, padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = F.softmax(logits, dim=-1)[0]
    pred_id = int(torch.argmax(probs).item())
    label = "Suspicious" if pred_id == 1 else "LooksOK"
    return label, float(probs[pred_id].item())


def main():
    st.set_page_config(page_title="demo — URL risk flags", layout="centered")
    st.title("demo — URL risk flags")
    st.caption("Rules + optional base DistilBERT (unfinetuned). Human review required.")

    examples = ["(type your own)"] + DEMO_URLS
    pick = st.selectbox("Example URL", examples)
    default = "" if pick.startswith("(type") else pick
    url = st.text_input("URL", value=default)
    use_model = st.checkbox("Also run DistilBERT score", value=True)

    if st.button("Analyze", type="primary"):
        if not url.strip():
            st.warning("Enter a URL first.")
            return
        flags = rule_flags(url.strip())
        st.subheader("Rule flags")
        st.write(flags if flags else ["none"])
        tip = "review carefully" if flags else "no rule flags"
        st.write(f"**Tip:** {tip}")

        if use_model:
            with st.spinner("Loading model / scoring…"):
                tokenizer, model = load_model()
                label, conf = model_score(url.strip(), tokenizer, model)
            st.subheader("Model score")
            st.write(f"**Label:** {label}")
            st.write(f"**Confidence:** {conf:.4f}")
            st.info("Model score is API demo only — not a URL-trained model.")


if __name__ == "__main__":
    main()
