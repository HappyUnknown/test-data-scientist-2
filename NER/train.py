import random
import spacy
from spacy.util import minibatch
from spacy.training.example import Example
from spacy.language import Language # Used for type hinting and best practice
import json

# --- 1. TRAINING DATA ---
def load_data_from_json(filepath: str) -> list:
    """
    Reads NER training data from a JSON file and converts it into the 
    spaCy-compatible list-of-tuples format: 
    (text, {'entities': [(start, end, label)]}).
    """
    
    try:
        # Load the raw data from the JSON file
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: The file '{filepath}' was not found.")
        return []
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON format in '{filepath}'. Check structure.")
        return []

    train_data_array = []
    
    for item in data:
        text = item.get('text', '')
        entities_list_of_lists = item.get('entities', [])
        
        # Convert the JSON's list of lists [[start, end, label]] 
        # into a list of tuples [(start, end, label)], which is required by spaCy
        entities_list_of_tuples = [tuple(entity) for entity in entities_list_of_lists]
        
        # Create the final spaCy training data format tuple
        train_data_array.append((text, {"entities": entities_list_of_tuples}))
        
    return train_data_array

train_data = load_data_from_json("mountain_ner_data.json")

# --- 2. SETUP AND INITIALIZATION ---

# Load the powerful pre-trained model (contains tok2vec, tagger, parser, etc.)
base_nlp: Language = spacy.load('en_core_web_md')

# Get or create the NER component
if 'ner' not in base_nlp.pipe_names:
    ner = base_nlp.add_pipe('ner', last=True)
else:
    ner = base_nlp.get_pipe('ner')

# Add the custom label to the NER component
for _, annotations in train_data:
    for ent in annotations['entities']:
        if ent[2] not in ner.labels:
            ner.add_label(ent[2])

# --- 3. TRAINING LOOP ---

# Temporarily disable all other components (like tagger, parser) to only train NER
other_pipes = [pipe for pipe in base_nlp.pipe_names if pipe != 'ner']
with base_nlp.disable_pipes(*other_pipes):
    # Initialize the optimizer for training
    optimizer = base_nlp.begin_training()

    epochs = 50
    for epoch in range(epochs):
        random.shuffle(train_data)
        losses = {}
        # Iterate over batches
        batches = minibatch(train_data, size=2)
        for batch in batches:
            examples = []
            for text, annotations in batch:
                # Create the Example object: The base_nlp.make_doc(text) tokenizes correctly 
                # using the vocabulary of the base model, and the annotations provide the gold standard.
                example = Example.from_dict(base_nlp.make_doc(text), annotations)
                examples.append(example)
            
            # Update the model's weights
            base_nlp.update(examples, drop=0.5, losses=losses)
        print(f'Epoch {epoch + 1}, losses: {losses}')

# --- 4. SAVING THE FUNCTIONAL PIPELINE (THE CRITICAL FIX) ---

output_dir = 'custom_ner_model'
base_nlp.to_disk(output_dir)
print(f"\nSaved functional model to {output_dir}")