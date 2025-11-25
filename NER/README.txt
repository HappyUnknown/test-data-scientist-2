Custom Mountain NER Model Documentation

1. Project Overview
This project implements a custom Named Entity Recognition (NER) pipeline using spaCy. The goal is to train a machine learning model to recognize and label specific entities—in this case, Mountains—within unstructured text.
The project is divided into three distinct modules: Data Generation (generate.py): Prepares labeled training data and exports it to a standard JSON format.
Training (train.py): Loads the data, initializes a pre-trained spaCy model, fine-tunes it on the new "MOUNTAIN" entity, and saves the artifact.
Inference (inference.py): Loads the custom-trained model to make predictions on new, unseen text.

2. Prerequisites
Before running the code, ensure the following dependencies are installed:

pip install spacy
python -m spacy download en_core_web_md

Note: The script uses en_core_web_md (medium model) which includes word vectors necessary for better training context.

3. Module 1: Data Generation
File: generate.py
This script defines the raw training data. It contains sentences labeled with the MOUNTAIN entity and specific character indices (Start Index, End Index). The script converts this spaCy-specific format (List of Tuples) into a JSON file, which is a more portable standard for data interchange.

4. Module 2: Model Training
File: train.py
This is the core logic of the pipeline. It performs the following steps:
Ingestion: Loads the mountain_ner_data.json file.
Pipeline Creation: Loads en_core_web_md, gets the NER pipe, and adds the new label.
Isolation: Disables other pipeline components (like the tagger and parser) to ensure only the NER component is updated.
Training: Iterates through the data for 50 epochs, shuffling and batching data to calculate loss and update weights.
Serialization: Saves the trained model to the custom_ner_model directory.
Setup: Batching, dropout, early stopping, and logging events handled by config.cfg.

5. Module 3: Inference & Testing
File: inference.py
This script demonstrates how to use the model in a production-like setting. It loads the artifact created by train.py (custom_ner_model) and runs it against sentences that the model has never seen before to verify that it correctly generalizes and extracts "MOUNTAIN" entities.

6. Execution Guide
To successfully run this project, execute the files in the following order:
Generate Data:

python generate.py

Output: A file named mountain_ner_data.json will be created in your directory.
Train Model:

python train.py

Output: You will see loss metrics printed for 50 epochs. A folder named custom_ner_model will be created containing the trained model.
Run Inference:

python inference.py

Output: The script will print the test sentences and the entities detected by your new model.