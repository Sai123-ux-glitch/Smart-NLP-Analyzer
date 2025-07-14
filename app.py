import streamlit as st
from nlp_modules.preprocessing import clean_text
from nlp_modules.ner_pos import perform_ner
from nlp_modules.pos import perform_pos  # ✅ This only loads default spaCy POS model
from nlp_modules.summarizer import summarize_text
from nlp_modules.sentiment import analyze_sentiment
from nlp_modules.keywords import extract_keywords
from utils import visualization
from spacy import displacy
import streamlit.components.v1 as components

# Ensure spaCy models are available (auto-download if missing)
from spacy.util import is_package
from spacy.cli import download

# Download en_core_web_sm if not already installed
if not is_package("en_core_web_sm"):
    download("en_core_web_sm")

# Download en_core_web_lg if you use it
if not is_package("en_core_web_lg"):
    download("en_core_web_lg")




st.set_page_config(page_title="Smart NLP Analyzer", layout="wide")
st.title("🧠 Smart NLP Analyzer")

# Upload or type text
uploaded_file = st.file_uploader("📄 Upload a .txt file", type=["txt"])
if uploaded_file:
    text_input = uploaded_file.read().decode("utf-8")
else:
    text_input = st.text_area("Or Enter Text to Analyze:", height=300)

# NER model selection
ner_model_option = st.radio(
    "🧬 Choose NER Model",
    ["Default (spaCy en_core_web_sm)", "Custom (Semiconductor NER)", "Compare Both"]
)
use_custom_ner = ner_model_option == "Custom (Semiconductor NER)"
compare_both_ner = ner_model_option == "Compare Both"

# Initialize session state
for key in ["analysis_done", "custom_ner", "default_ner", "custom_doc", "default_doc",
            "pos", "doc", "ner", "ner_summary"]:
    if key not in st.session_state:
        st.session_state[key] = None

# Analyze
if st.button("Analyze") and text_input:
    st.session_state.cleaned = clean_text(text_input)
    
    if compare_both_ner:
        st.session_state.default_ner, st.session_state.default_ner_summary, st.session_state.default_doc = perform_ner(text_input, use_custom=False)
        st.session_state.custom_ner, st.session_state.custom_ner_summary, st.session_state.custom_doc = perform_ner(text_input, use_custom=True)

    
    else:
        ner, ner_summary, doc = perform_ner(text_input, use_custom=use_custom_ner)
        st.session_state.ner = ner
        st.session_state.ner_summary = ner_summary
        st.session_state.doc = doc

    # Always use default POS tagger
    st.session_state.pos = perform_pos(text_input)

    # Shared
    st.session_state.summary = summarize_text(text_input)
    st.session_state.sentiment = analyze_sentiment(text_input)
    st.session_state.keywords = extract_keywords(st.session_state.cleaned)
    st.session_state.analysis_done = True

# ======================= DISPLAY RESULTS =========================
if st.session_state.analysis_done:

    #st.subheader("🔹 Cleaned Text")
    #st.write(st.session_state.cleaned)

    # NER
    if compare_both_ner:
        col1, col2 = st.columns(2)

            
        color_map = {
            "ORG": "#1f77b4",
            "PRODUCT": "#ff7f0e",
            "TECH": "#2ca02c",
            "APPLICATION": "#d62728",
            "LOCATION": "#9467bd",
            "DATE": "#8c564b"
        }

        with col1:
            st.subheader("🧠 Default NER")
            if st.session_state.default_doc:
                html_default = displacy.render(st.session_state.default_doc, style="ent", page=True)
                components.html(html_default, height=300, scrolling=True)
            
            st.subheader("📊 Default Entities")
            default_summary = st.session_state.get("default_ner_summary", {})  # if available
            if default_summary:
                for label, entities in default_summary.items():
                    color = color_map.get(label, "#cccccc")
                    st.markdown(f"<h5 style='color:{color}; margin-top:1em;'>{label}</h5>", unsafe_allow_html=True)
                    tag_html = ""
                    for ent_text, count in entities.items():
                        tag_html += f"<span style='background-color:{color}; color:#fff; padding:4px 8px; border-radius:12px; margin:4px; display:inline-block'>{ent_text}: {count}x</span>"
                    st.markdown(tag_html, unsafe_allow_html=True)

        with col2:
            st.subheader("🔬 Custom NER")
            if st.session_state.custom_doc:
                html_custom = displacy.render(st.session_state.custom_doc, style="ent", page=True)
                components.html(html_custom, height=300, scrolling=True)

            st.subheader("📊 Custom Entities")
            custom_summary = st.session_state.get("custom_ner_summary", {})  # this is being overwritten earlier; fix this if needed
            if custom_summary:
                for label, entities in custom_summary.items():
                    color = color_map.get(label, "#cccccc")
                    st.markdown(f"<h5 style='color:{color}; margin-top:1em;'>{label}</h5>", unsafe_allow_html=True)
                    tag_html = ""
                    for ent_text, count in entities.items():
                        tag_html += f"<span style='background-color:{color}; color:#fff; padding:4px 8px; border-radius:12px; margin:4px; display:inline-block'>{ent_text}: {count}x</span>"
                    st.markdown(tag_html, unsafe_allow_html=True)

    else:
        if st.checkbox("🧠 Show Named Entities"):
            st.subheader("🔹 Named Entities (Highlighted in Text)")
            if st.session_state.doc:
                html = displacy.render(st.session_state.doc, style="ent", page=True)
                components.html(html, height=300, scrolling=True)

            # st.subheader("📊 Entity Type Summary")
            # for label, entities in st.session_state.ner_summary.items():
            #     st.markdown(f"**{label}**")
            #     for ent_text, count in entities.items():
            #         st.write(f"- {ent_text}: {count} time(s)")

            st.subheader("📊 Entity Type Summary")

            color_map = {
                "ORG": "#1f77b4",
                "PRODUCT": "#ff7f0e",
                "TECH": "#2ca02c",
                "APPLICATION": "#d62728",
                "LOCATION": "#9467bd",
                "DATE": "#8c564b"
            }

            for label, entities in st.session_state.ner_summary.items():
                color = color_map.get(label, "#cccccc")
                st.markdown(f"<h5 style='color:{color}; margin-top:1em;'>{label}</h5>", unsafe_allow_html=True)
                tag_html = ""
                for ent_text, count in entities.items():
                    tag_html += f"<span style='background-color:{color}; color:#fff; padding:4px 8px; border-radius:12px; margin:4px; display:inline-block'>{ent_text}: {count}x</span>"
                st.markdown(tag_html, unsafe_allow_html=True)


            visualization.plot_ner_distribution(st.session_state.ner)
        

    # POS display (default only)
    if st.checkbox("🔤 Show POS Tags"):
        st.subheader("🔹 Part-of-Speech Tags")

        styled_tokens = []
        for word, pos in st.session_state.pos or []:
            color = {
                "NOUN": "#1f77b4",
                "PROPN": "#2ca02c",
                "VERB": "#d62728",
                "ADJ": "#ff7f0e",
                "ADV": "#9467bd",
                "ADP": "#17becf",
                "PUNCT": "#7f7f7f",
                "NUM": "#8c564b",
                "AUX": "#e377c2",
                "PART": "#bcbd22",
            }.get(pos, "#cccccc")

            styled_tokens.append(
                f"<span style='background-color:{color}; padding:3px 6px; border-radius:4px; margin:2px; display:inline-block'><b>{word}</b> <sub>{pos}</sub></span>"
            )

        st.markdown(" ".join(styled_tokens), unsafe_allow_html=True)
        st.markdown("")
        visualization.plot_pos_distribution(st.session_state.pos or [])

    # Summary
    if st.checkbox("📄 Show Summary"):
        st.subheader("🔹 Summary")
        st.write(st.session_state.summary)
        st.download_button("📥 Download Summary", st.session_state.summary, file_name="summary.txt")
    
    
    # Sentiment


    if st.checkbox("💬 Show Sentiment"):
        st.subheader("🔹 Sentiment")

        # Select sentiment analysis method
        use_transformer_sentiment = st.radio(
            "Choose Sentiment Model",
            ["TextBlob (Default)", "Transformer-based (RoBERTa)"],
            horizontal=True
        ) == "Transformer-based (RoBERTa)"

        sentiment_result = analyze_sentiment(text_input, use_transformer=use_transformer_sentiment)

        # Display results
        st.markdown(
            f"### {sentiment_result['emoji']} {sentiment_result['label']}"
        )
        if sentiment_result["source"] == "Transformer":
             st.write(f"**Confidence**: {sentiment_result['confidence']}%")
        st.caption(f"🔍 Source: {sentiment_result['source']}")


    # Keywords
    if st.checkbox("🏷️ Show Keywords"):
        st.subheader("🔹 Keywords")
        st.write(st.session_state.keywords)
        st.download_button("📥 Download Keywords", "\n".join(st.session_state.keywords), file_name="keywords.txt")




# import streamlit as st
# from nlp_modules.preprocessing import clean_text
# from nlp_modules.ner_pos import perform_ner
# from nlp_modules.pos import perform_pos  # ✅ This only loads default spaCy POS model
# from nlp_modules.summarizer import summarize_text
# from nlp_modules.sentiment import analyze_sentiment
# from nlp_modules.keywords import extract_keywords
# from utils import visualization
# from spacy import displacy
# import streamlit.components.v1 as components

# st.set_page_config(page_title="Smart NLP Analyzer", layout="wide")
# st.title("🧠 Smart NLP Analyzer")

# # Upload or type text
# uploaded_file = st.file_uploader("📄 Upload a .txt file", type=["txt"])
# if uploaded_file:
#     text_input = uploaded_file.read().decode("utf-8")
# else:
#     text_input = st.text_area("Or Enter Text to Analyze:", height=300)

# # Initialize session state
# for key in [
#     "analysis_done", "custom_ner", "default_ner",
#     "custom_doc", "default_doc", "pos", "doc", "ner", "ner_summary",
#     "cleaned", "summary", "sentiment", "keywords", "ner_model_option"
# ]:
#     if key not in st.session_state:
#         st.session_state[key] = None

# analyze_clicked = st.button("🔍 Analyze")

# if analyze_clicked:
#     if not text_input or not isinstance(text_input, str) or not text_input.strip():
#         st.warning("⚠️ Please upload a file or enter some text before analyzing.")
#     else:
#         # Proceed with analysis
#         st.session_state.cleaned = clean_text(text_input)
#         ...


# # NER model selection
# ner_model_option = st.radio(
#     "🧬 Choose NER Model",
#     ["Default (spaCy en_core_web_sm)", "Custom (Marvell NER)", "Compare Both"]
# )
# use_custom_ner = ner_model_option == "Custom (Semiconductor NER)"
# compare_both_ner = ner_model_option == "Compare Both"

# #ner

# if compare_both_ner:
#     st.session_state.default_ner, st.session_state.default_ner_summary, st.session_state.default_doc = perform_ner(text_input, use_custom=False)
#     st.session_state.custom_ner, st.session_state.custom_ner_summary, st.session_state.custom_doc = perform_ner(text_input, use_custom=True)

    
# else:
#     ner, ner_summary, doc = perform_ner(text_input, use_custom=use_custom_ner)
#     st.session_state.ner = ner
#     st.session_state.ner_summary = ner_summary
#     st.session_state.doc = doc



    
#     # Always use default POS tagger
#     st.session_state.pos = perform_pos(text_input)

#     # Shared
#     st.session_state.summary = summarize_text(text_input)
#     st.session_state.sentiment = analyze_sentiment(text_input)
#     st.session_state.keywords = extract_keywords(st.session_state.cleaned)
#     st.session_state.analysis_done = True

# # ======================= DISPLAY RESULTS =========================
# if st.session_state.analysis_done:

#     st.subheader("🔹 Cleaned Text")
#     st.write(st.session_state.cleaned)

#     # NER
#     if compare_both_ner:
#         col1, col2 = st.columns(2)

            
#         color_map = {
#             "ORG": "#1f77b4",
#             "PRODUCT": "#ff7f0e",
#             "TECH": "#2ca02c",
#             "APPLICATION": "#d62728",
#             "LOCATION": "#9467bd",
#             "DATE": "#8c564b"
#         }

#         with col1:
#             st.subheader("🧠 Default NER")
#             if st.session_state.default_doc:
#                 html_default = displacy.render(st.session_state.default_doc, style="ent", page=True)
#                 components.html(html_default, height=300, scrolling=True)
            
#             st.subheader("📊 Default Entities")
#             default_summary = st.session_state.get("default_ner_summary", {})  # if available
#             if default_summary:
#                 for label, entities in default_summary.items():
#                     color = color_map.get(label, "#cccccc")
#                     st.markdown(f"<h5 style='color:{color}; margin-top:1em;'>{label}</h5>", unsafe_allow_html=True)
#                     tag_html = ""
#                     for ent_text, count in entities.items():
#                         tag_html += f"<span style='background-color:{color}; color:#fff; padding:4px 8px; border-radius:12px; margin:4px; display:inline-block'>{ent_text}: {count}x</span>"
#                     st.markdown(tag_html, unsafe_allow_html=True)

#         with col2:
#             st.subheader("🔬 Custom NER")
#             if st.session_state.custom_doc:
#                 html_custom = displacy.render(st.session_state.custom_doc, style="ent", page=True)
#                 components.html(html_custom, height=300, scrolling=True)

#             st.subheader("📊 Custom Entities")
#             custom_summary = st.session_state.get("custom_ner_summary", {})  # this is being overwritten earlier; fix this if needed
#             if custom_summary:
#                 for label, entities in custom_summary.items():
#                     color = color_map.get(label, "#cccccc")
#                     st.markdown(f"<h5 style='color:{color}; margin-top:1em;'>{label}</h5>", unsafe_allow_html=True)
#                     tag_html = ""
#                     for ent_text, count in entities.items():
#                         tag_html += f"<span style='background-color:{color}; color:#fff; padding:4px 8px; border-radius:12px; margin:4px; display:inline-block'>{ent_text}: {count}x</span>"
#                     st.markdown(tag_html, unsafe_allow_html=True)

#     else:
#         if st.checkbox("🧠 Show Named Entities"):
#             st.subheader("🔹 Named Entities (Highlighted in Text)")
#             if st.session_state.doc:
#                 html = displacy.render(st.session_state.doc, style="ent", page=True)
#                 components.html(html, height=300, scrolling=True)

#             # st.subheader("📊 Entity Type Summary")
#             # for label, entities in st.session_state.ner_summary.items():
#             #     st.markdown(f"**{label}**")
#             #     for ent_text, count in entities.items():
#             #         st.write(f"- {ent_text}: {count} time(s)")

#             st.subheader("📊 Entity Type Summary")

#             color_map = {
#                 "ORG": "#1f77b4",
#                 "PRODUCT": "#ff7f0e",
#                 "TECH": "#2ca02c",
#                 "APPLICATION": "#d62728",
#                 "LOCATION": "#9467bd",
#                 "DATE": "#8c564b"
#             }

#             for label, entities in st.session_state.ner_summary.items():
#                 color = color_map.get(label, "#cccccc")
#                 st.markdown(f"<h5 style='color:{color}; margin-top:1em;'>{label}</h5>", unsafe_allow_html=True)
#                 tag_html = ""
#                 for ent_text, count in entities.items():
#                     tag_html += f"<span style='background-color:{color}; color:#fff; padding:4px 8px; border-radius:12px; margin:4px; display:inline-block'>{ent_text}: {count}x</span>"
#                 st.markdown(tag_html, unsafe_allow_html=True)


#             visualization.plot_ner_distribution(st.session_state.ner)
        

#     # POS display (default only)
#     if st.checkbox("🔤 Show POS Tags"):
#         st.subheader("🔹 Part-of-Speech Tags")

#         styled_tokens = []
#         for word, pos in st.session_state.pos or []:
#             color = {
#                 "NOUN": "#1f77b4",
#                 "PROPN": "#2ca02c",
#                 "VERB": "#d62728",
#                 "ADJ": "#ff7f0e",
#                 "ADV": "#9467bd",
#                 "ADP": "#17becf",
#                 "PUNCT": "#7f7f7f",
#                 "NUM": "#8c564b",
#                 "AUX": "#e377c2",
#                 "PART": "#bcbd22",
#             }.get(pos, "#cccccc")

#             styled_tokens.append(
#                 f"<span style='background-color:{color}; padding:3px 6px; border-radius:4px; margin:2px; display:inline-block'><b>{word}</b> <sub>{pos}</sub></span>"
#             )

#         st.markdown(" ".join(styled_tokens), unsafe_allow_html=True)
#         st.markdown("")
#         visualization.plot_pos_distribution(st.session_state.pos or [])

#     # Summary
#     if st.checkbox("📄 Show Summary"):
#         st.subheader("🔹 Summary")
#         st.write(st.session_state.summary)
#         st.download_button("📥 Download Summary", st.session_state.summary, file_name="summary.txt")
    
    
#     # Sentiment


#     if st.checkbox("💬 Show Sentiment"):
#         st.subheader("🔹 Sentiment")

#         # Select sentiment analysis method
#         use_transformer_sentiment = st.radio(
#             "Choose Sentiment Model",
#             ["TextBlob (Default)", "Transformer-based (RoBERTa)"],
#             horizontal=True
#         ) == "Transformer-based (RoBERTa)"

#         sentiment_result = analyze_sentiment(text_input, use_transformer=use_transformer_sentiment)

#         # Display results
#         st.markdown(
#             f"### {sentiment_result['emoji']} {sentiment_result['label']}"
#         )
#         if sentiment_result["source"] == "Transformer":
#              st.write(f"**Confidence**: {sentiment_result['confidence']}%")
#         st.caption(f"🔍 Source: {sentiment_result['source']}")


#     # Keywords
#     if st.checkbox("🏷️ Show Keywords"):
#         st.subheader("🔹 Keywords")
#         st.write(st.session_state.keywords)
#         st.download_button("📥 Download Keywords", "\n".join(st.session_state.keywords), file_name="keywords.txt")
