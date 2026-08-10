"""
Smart MCQ Solver - Streamlit app (Streamlit Community Cloud).

Serves a DeBERTa-v3-base model fine-tuned with LoRA on the Smart MCQ Solver
Challenge. Each answer option is scored as a (prompt, option) pair; the five
scores are soft-maxed to confidences and the top-3 options are shown.
"""

import os
import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

OPTIONS = ["A", "B", "C", "D", "E"]
BASE_MODEL = "microsoft/deberta-v3-base"
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
MAX_LEN = 256

EXAMPLES = {
    "Capital of France": (
        "What is the capital of France?",
        ["Berlin", "Paris", "Rome", "Madrid", "Lisbon"]),
    "Photosynthesis": (
        "Which gas do plants primarily absorb from the atmosphere for photosynthesis?",
        ["Oxygen", "Nitrogen", "Carbon dioxide", "Hydrogen", "Helium"]),
    "General relativity": (
        "Who developed the theory of general relativity?",
        ["Isaac Newton", "Niels Bohr", "Albert Einstein", "Galileo Galilei", "Max Planck"]),
}

st.set_page_config(page_title="Smart MCQ Solver", page_icon="🧠", layout="centered")


@st.cache_resource(show_spinner="Loading DeBERTa-v3 model (first run downloads ~370 MB)...")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    base = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=1, use_safetensors=True)
    model = PeftModel.from_pretrained(base, MODEL_DIR).eval()
    return tokenizer, model


@torch.no_grad()
def rank_options(tokenizer, model, prompt, options):
    """Return {letter: confidence} for the non-empty options, soft-maxed."""
    present = {k: v.strip() for k, v in options.items() if v.strip()}
    logits = {}
    for k, text in present.items():
        enc = tokenizer(prompt, text, truncation=True, max_length=MAX_LEN,
                        return_tensors="pt")
        logits[k] = float(model(**enc).logits.squeeze())
    keys = list(logits)
    probs = torch.softmax(torch.tensor([logits[k] for k in keys]), dim=0).tolist()
    return {k: p for k, p in zip(keys, probs)}


def set_example(ex):
    prompt, opts = ex
    st.session_state["prompt"] = prompt
    for letter, text in zip(OPTIONS, opts):
        st.session_state[letter] = text


# ── UI ───────────────────────────────────────────────────────────────────────
st.title("🧠 Smart MCQ Solver")
st.caption(
    "DeBERTa-v3-base fine-tuned with **LoRA** on the Smart MCQ Solver Challenge "
    "(IIT Madras BSDA2001P). Enter a question and its five options; the model "
    "ranks them and returns the **top-3** with confidence scores."
)

for key in ["prompt"] + OPTIONS:
    st.session_state.setdefault(key, "")

with st.expander("Try an example"):
    cols = st.columns(len(EXAMPLES))
    for col, (name, ex) in zip(cols, EXAMPLES.items()):
        col.button(name, use_container_width=True, on_click=set_example, args=(ex,))

st.text_area("Question / prompt", key="prompt", height=80,
             placeholder="Type the multiple-choice question here...")
c1, c2 = st.columns(2)
c1.text_input("Option A", key="A")
c2.text_input("Option B", key="B")
c3, c4 = st.columns(2)
c3.text_input("Option C", key="C")
c4.text_input("Option D", key="D")
st.text_input("Option E", key="E")

if st.button("Solve", type="primary", use_container_width=True):
    prompt = st.session_state["prompt"].strip()
    options = {k: st.session_state[k] for k in OPTIONS}
    if not prompt:
        st.warning("Please enter a question.")
    elif sum(bool(v.strip()) for v in options.values()) < 2:
        st.warning("Please provide at least two answer options.")
    else:
        tokenizer, model = load_model()
        conf = rank_options(tokenizer, model, prompt, options)
        ranked = sorted(conf, key=conf.get, reverse=True)

        st.subheader("Predicted ranking")
        medals = ["1st", "2nd", "3rd"]
        for i, k in enumerate(ranked[:3]):
            st.markdown(f"**{medals[i]}  ·  Option {k}** — {options[k]}")
        st.divider()
        for k in ranked:
            st.progress(conf[k], text=f"Option {k}  ·  {conf[k] * 100:.1f}%")

st.markdown(
    "<sub>Model: single DeBERTa-v3-base + LoRA (one fold of the 5-fold ensemble "
    "that scored 0.7556 MAP@3). Blank options are ignored.</sub>",
    unsafe_allow_html=True,
)
