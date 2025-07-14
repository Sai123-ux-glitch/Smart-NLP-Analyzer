import json
import random
import spacy
from spacy.tokens import DocBin
from spacy.util import filter_spans
from tqdm import tqdm

# Load blank English NLP pipeline
nlp = spacy.blank("en")

# Load your labeled JSON data
with open("marvell_ner_50.json", "r", encoding="utf8") as f:
    data = json.load(f)

# Shuffle data for better train/dev split
random.shuffle(data)

# Split 80% train, 20% dev
split = int(len(data) * 0.8)
train_data = data[:split]
dev_data = data[split:]

def convert_to_spacy(data, output_file):
    doc_bin = DocBin()
    for item in tqdm(data, desc=f"Processing {output_file}"):
        text = item["text"]
        ents = []
        doc = nlp.make_doc(text)
        for start, end, label in item["entities"]:
            span = doc.char_span(start, end, label=label, alignment_mode="contract")
            if span:
                ents.append(span)
        doc.ents = filter_spans(ents)
        doc_bin.add(doc)
    doc_bin.to_disk(output_file)

# Convert and save both train and dev files
convert_to_spacy(train_data, "train.spacy")
convert_to_spacy(dev_data, "dev.spacy")
