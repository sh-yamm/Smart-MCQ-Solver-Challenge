"""
Smart MCQ Solver - Streamlit app (Streamlit Community Cloud).

Serves a DeBERTa-v3-base model fine-tuned with LoRA on the Smart MCQ Solver
Challenge. Each answer option is scored as a (prompt, option) pair; the five
scores are soft-maxed to confidences and the top-3 options are shown.
"""

import os
import torch
# Streamlit's file-watcher introspects torch.classes on every rerun, which raises
# and corrupts the transformers lazy import ("cannot import name AutoTokenizer").
# Neutralising torch.classes' path stops that, and we also defer the heavy
# transformers/peft imports into the cached loader below so they never run during
# the watched module pass. Together this works on Streamlit Cloud (where the
# fileWatcherType config is not reliably honored).
torch.classes.__path__ = []
import streamlit as st

OPTIONS = ["A", "B", "C", "D", "E"]
BASE_MODEL = "microsoft/deberta-v3-base"
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
MAX_LEN = 256

# Three real questions from the competition test set (data/test.csv),
# boilerplate wrappers stripped for readability.
EXAMPLES = {
    "Why the sun looks yellow": (
        "What is the reason for the sun appearing slightly yellowish when viewed from Earth?",
        ["The sun appears yellowish due to a reflection of the Earth's atmosphere.", "The longer wavelengths of light, such as red and yellow, are not scattered away and are directly visible when looking towards the sun.", "The sun appears yellowish due to the scattering of all colors of light, mainly blue and green, in the Earth's atmosphere.", "The sun emits a yellow light due to its own spectrum, which is visible when viewed from Earth.", "The atmosphere absorbs the shorter wavelengths of light, such as blue and red, leaving only the longer wavelengths of light, such as green and yellow, visible when looking towards the sun."]),
    "Landau-Lifshitz-Gilbert eq.": (
        "What is the Landau-Lifshitz-Gilbert equation used for in physics?",
        ["The Landau-Lifshitz-Gilbert equation is a differential equation used to describe the precessional motion of magnetization M in a liquid, and is commonly used in micromagnetics to model the effects of a magnetic field on ferromagnetic materials.", "The Landau-Lifshitz-Gilbert equation is a differential equation used to describe the precessional motion of magnetization M in a solid, and is commonly used in astrophysics to model the effects of a magnetic field on celestial bodies.", "The Landau-Lifshitz-Gilbert equation is a differential equation used to describe the precessional motion of magnetization M in a solid, and is commonly used in micromagnetics to model the effects of a magnetic field on ferromagnetic materials.", "The Landau-Lifshitz-Gilbert equation is a differential equation used to describe the precessional motion of magnetization M in a solid, and is commonly used in macro-magnetics to model the effects of a magnetic field on ferromagnetic materials.", "The Landau-Lifshitz-Gilbert equation is a differential equation used to describe the precessional motion of magnetization M in a liquid, and is commonly used in macro-magnetics to model the effects of a magnetic field on ferromagnetic materials."]),
    "JWST galaxy redshift": (
        "What is the estimated redshift of CEERS-93316, a candidate high-redshift galaxy observed by the James Webb Space Telescope?",
        ["Approximately z = 6.0, corresponding to 1 billion years after the Big Bang.", "Approximately z = 16.7, corresponding to 235.8 million years after the Big Bang.", "Approximately z = 3.0, corresponding to 5 billion years after the Big Bang.", "Approximately z = 10.0, corresponding to 13 billion years after the Big Bang.", "Approximately z = 13.0, corresponding to 30 billion light-years away from Earth."]),
}

st.set_page_config(page_title="Smart MCQ Solver", page_icon="🧠", layout="centered")


@st.cache_resource(show_spinner="Loading DeBERTa-v3 model (first run downloads ~370 MB)...")
def load_model():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from peft import PeftModel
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
