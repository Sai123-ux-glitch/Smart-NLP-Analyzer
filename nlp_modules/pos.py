import spacy

def load_pos_model(use_custom=False):
    if use_custom:
        return spacy.load("pos_training/model-best")  # Path to your custom POS model
    else:
        return spacy.load("en_core_web_sm")

def perform_pos(text, use_custom=False):
    nlp = load_pos_model(use_custom)
    doc = nlp(text)
    pos_tags = [(token.text, token.pos_) for token in doc]
    return pos_tags
