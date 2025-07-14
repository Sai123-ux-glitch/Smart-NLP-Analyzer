from transformers import pipeline

summarizer = pipeline("summarization")

def summarize_text(text):
    if len(text.split()) < 30:
        return text
    summary = summarizer(text, max_length=60, min_length=20, do_sample=False)
    return summary[0]['summary_text']

