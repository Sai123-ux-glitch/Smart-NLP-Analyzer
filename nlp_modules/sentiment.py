# from textblob import TextBlob

# def analyze_sentiment(text):
#     blob = TextBlob(text)
#     polarity = blob.sentiment.polarity
#     subjectivity = blob.sentiment.subjectivity
#     label = "POSITIVE" if polarity > 0.1 else "NEGATIVE" if polarity < -0.1 else "NEUTRAL"
#     return {
#         "label": label,
#         "polarity": polarity,
#         "subjectivity": subjectivity
#     }


from textblob import TextBlob
from transformers import pipeline
import torch

# Load transformer-based sentiment model only once
_transformer_pipeline = None

def analyze_sentiment(text, use_transformer=False):
    global _transformer_pipeline

    if not use_transformer:
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity

        if polarity > 0.1:
            label = "Positive"
            emoji = "😊"
        elif polarity < -0.1:
            label = "Negative"
            emoji = "😠"
        else:
            label = "Neutral"
            emoji = "😐"

        return {
            "source": "TextBlob",
            "label": label,
            "emoji": emoji,
            "score": polarity,
            "subjectivity": subjectivity,
            "confidence": None
        }

    else:
        if _transformer_pipeline is None:
            _transformer_pipeline = pipeline(
                "sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment",
                device=0 if torch.cuda.is_available() else -1
            )

        result = _transformer_pipeline(text)[0]
        label_map = {
            "LABEL_0": ("Negative", "😠"),
            "LABEL_1": ("Neutral", "😐"),
            "LABEL_2": ("Positive", "😊")
        }

        label, emoji = label_map.get(result["label"], ("Unknown", "❓"))
        return {
            "source": "Transformer",
            "label": label,
            "emoji": emoji,
            "score": None,
            "subjectivity": None,
            "confidence": round(result["score"] * 100, 2)
        }
