import streamlit as st
from utils.model_loader import load_model
from utils.explain import get_prediction_and_attn, merge_subwords
from utils.visualizer import plot_heatmap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Sentiment XAI Demo", layout="wide")
st.title("NLP XAI: Sentiment Analysis with Attention Visualization")

@st.cache_resource
def get_model():
    return load_model()

model, tokenizer = get_model()

text_input = st.text_area("Input your review:", value="The cake tastes great but it is too expensive")
run_btn = st.button("Run Analysis")

if run_btn and text_input:
    tokens, attn_scores, label, conf = get_prediction_and_attn(model, tokenizer, text_input)
    words, word_scores = merge_subwords(tokens, attn_scores)

    st.subheader(f"Prediction: {label}")
    st.write(f"Confidence: {conf:.3f}")

    st.write("### Word Importance Scores")
    for w, s in zip(words, word_scores):
        st.markdown(f"<span style='background-color:rgba(255,0,0,{s})'>{w}</span>", unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(len(words)*0.8,2))
    import numpy as np
    scores = np.array(word_scores).reshape(1,-1)
    im = ax.imshow(scores, cmap="Reds", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(words)))
    ax.set_xticklabels(words, rotation=30, ha="right")
    ax.set_yticks([])
    plt.colorbar(im, ax=ax, shrink=0.6)
    plt.title("Word Importance Heatmap")
    st.pyplot(fig)
