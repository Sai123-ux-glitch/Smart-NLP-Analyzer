# 🧠 Smart NLP Analyzer

A unified NLP toolkit with a Streamlit web interface that performs:
- Text Cleaning (NLTK)
- Named Entity Recognition (spaCy)
- POS Tagging (spaCy)
- Summarization (transformers)
- Sentiment Analysis (TextBlob)
- Keyword Extraction (RAKE)

## 🚀 How to Run

```bash
git clone https://github.com/ambershukla1998/Smart-NLP-Analyzer.git
cd Smart-NLP-Analyzer

python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

pip install -r requirements.txt
python -m spacy download en_core_web_sm

streamlit run app.py
```
