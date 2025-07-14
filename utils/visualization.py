import matplotlib.pyplot as plt
import streamlit as st
from collections import Counter

def plot_ner_distribution(entities):
    labels = [ent[1] for ent in entities]  # Extract entity labels like ORG, GPE, etc.
    counts = Counter(labels)

    st.subheader("📊 Named Entity Distribution")
    fig, ax = plt.subplots()
    ax.bar(counts.keys(), counts.values(), color='skyblue')
    ax.set_ylabel("Count")
    ax.set_title("NER Tag Frequency")
    st.pyplot(fig)

def plot_pos_distribution(pos_tags):
    labels = [tag[1] for tag in pos_tags]  # Extract POS tags like NOUN, PROPN, etc.
    counts = Counter(labels)

    st.subheader("📊 POS Tag Distribution")
    fig, ax = plt.subplots()
    ax.bar(counts.keys(), counts.values(), color='salmon')
    ax.set_ylabel("Count")
    ax.set_title("POS Tag Frequency")
    st.pyplot(fig)
