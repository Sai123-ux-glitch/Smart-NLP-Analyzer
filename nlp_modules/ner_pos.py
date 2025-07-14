# import spacy
# from collections import defaultdict

# def load_model(use_custom=False):
#     if use_custom:
#         return spacy.load("ner_training/model-best")  # Custom model path
#     else:
#         return spacy.load("en_core_web_sm")

# def perform_ner_pos(text, use_custom=False):
#     nlp = load_model(use_custom)
#     doc = nlp(text)

#     ner = [(ent.text, ent.label_) for ent in doc.ents]
#     pos = [(token.text, token.pos_) for token in doc]

#     # Grouped NER summary
#     ner_summary = defaultdict(lambda: defaultdict(int))
#     for ent_text, ent_label in ner:
#         ner_summary[ent_label][ent_text] += 1

#     return ner, pos, ner_summary, doc

# nlp_modules/ner_pos.py
import spacy
from collections import defaultdict

def load_model(use_custom=False):
    if use_custom:
        return spacy.load("ner_training/model-best")
    else:
        return spacy.load("en_core_web_sm")

def perform_ner(text, use_custom=False):
    nlp = load_model(use_custom)
    doc = nlp(text)
    ner = [(ent.text, ent.label_) for ent in doc.ents]
    ner_summary = defaultdict(lambda: defaultdict(int))
    for ent_text, ent_label in ner:
        ner_summary[ent_label][ent_text] += 1
    return ner, ner_summary, doc

# def perform_pos(text, use_custom=False):
#     nlp = load_model(use_custom)
#     doc = nlp(text)
#     pos = [(token.text, token.pos_) for token in doc]
#     return pos, doc
