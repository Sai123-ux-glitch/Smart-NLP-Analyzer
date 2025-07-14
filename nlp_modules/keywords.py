from rake_nltk import Rake
from nltk.tokenize import sent_tokenize, word_tokenize, TreebankWordTokenizer
from nltk.corpus import stopwords
import nltk

nltk.download("stopwords", quiet=True)

def extract_keywords(text):
    # Use custom RAKE with safe tokenizer
    tokenizer = TreebankWordTokenizer()
    rake = Rake(
        stopwords=stopwords.words("english"),
        word_tokenizer=tokenizer.tokenize,
        sentence_tokenizer=lambda x: [x]  # ⛔️ disables sentence tokenization
    )
    rake.extract_keywords_from_text(text)
    return rake.get_ranked_phrases()
