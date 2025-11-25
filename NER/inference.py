import spacy

# --- 5. INFERENCE AND TESTING ---

# Load the newly trained and saved functional pipeline
output_dir = 'custom_ner_model'
trained_nlp = spacy.load(output_dir)

test_texts = [
    "I saw K2 and Mount Fuji in a documentary.",
    "I want to climb Mount Everest once."
]

for text in test_texts:
    doc = trained_nlp(text)
    print(f'Text: {text}')
    # Filter for the custom MOUNTAIN label
    print('Entities:', [(ent.text, ent.label_) for ent in doc.ents if ent.label_ == 'MOUNTAIN'])
    print()