import json

# --- DATA SOURCE: Combined and Corrected Mountain NER Data ---

# This data includes original entries, index corrections, and Kilimanjaro reinforcements.
final_train_data = [
    # --- Original Entries (Indices Verified and Corrected) ---
    ("We plan to climb Mount Fuji next summer.", {"entities": [(17, 27, "MOUNTAIN")]}),
    ("Is K2 the most difficult mountain?", {"entities": [(3, 5, "MOUNTAIN")]}),
    ("The expedition reached the summit of Everest.", {"entities": [(33, 40, "MOUNTAIN")]}),
    ("Have you ever hiked the Matterhorn?", {"entities": [(23, 33, "MOUNTAIN")]}),
    ("Kilimanjaro is located in Tanzania.", {"entities": [(0, 12, "MOUNTAIN")]}),

    ("She dreams of ascending Mount Kilimanjaro.", {"entities": [(21, 40, "MOUNTAIN")]}),
    ("The Andes Mountains stretch along South America.", {"entities": [(4, 19, "MOUNTAIN")]}),
    ("Pikes Peak is a popular spot in Colorado.", {"entities": [(0, 10, "MOUNTAIN")]}),
    ("We are driving near the Rocky Mountains.", {"entities": [(23, 38, "MOUNTAIN")]}),
    ("The tallest mountain in the world is Mount Everest.", {"entities": [(40, 53, "MOUNTAIN")]}),

    ("Can you see Denali from here?", {"entities": [(11, 17, "MOUNTAIN")]}),
    ("Many people visit Mount Rainier National Park.", {"entities": [(16, 28, "MOUNTAIN")]}),
    ("I read a book about ascending Mont Blanc.", {"entities": [(30, 40, "MOUNTAIN")]}),
    ("Did Sir Edmund Hillary climb Mount Everest?", {"entities": [(30, 43, "MOUNTAIN")]}),
    ("Our journey took us around Mount Hood.", {"entities": [(31, 40, "MOUNTAIN")]}),
    
    # --- Negative Examples (Non-Mountain) ---
    ("I went hiking near the stream today.", {"entities": []}),
    ("The mountain range is called the Appalachians.", {"entities": [(27, 41, "MOUNTAIN")]}),
    ("We stopped at the base of Mount Aconcagua.", {"entities": [(24, 40, "MOUNTAIN")]}),
    ("The volcano is dormant.", {"entities": []}),
    ("Hiking the Dolomites is a challenge.", {"entities": [(12, 23, "MOUNTAIN")]}),

    # --- Kilimanjaro Reinforcement (Fixing Generalization) ---
    ("Kilimanjaro is the highest point in Africa.", {"entities": [(0, 12, "MOUNTAIN")]}),
    ("We are planning a trek to Kilimanjaro.", {"entities": [(26, 38, "MOUNTAIN")]}),
    ("The hike around Kilimanjaro took seven days.", {"entities": [(17, 29, "MOUNTAIN")]}),
    ("I finally saw Kilimanjaro through the clouds.", {"entities": [(11, 23, "MOUNTAIN")]}),
    ("Kilimanjaro is a volcano.", {"entities": [(0, 12, "MOUNTAIN")]}),
]

def convert_to_json_format(data):
    """
    Converts the spaCy list-of-tuples format into a list of dictionaries 
    suitable for JSON export.
    """
    json_list = []
    for text, annot in data:
        # Reformat annotations from list of tuples to list of lists for JSON output
        entities_list = [list(entity) for entity in annot.get('entities', [])]
        
        json_list.append({
            "text": text,
            "entities": entities_list
        })
    return json_list

if __name__ == '__main__':
    # Convert the Python list to the desired JSON list of dictionaries
    json_output_data = convert_to_json_format(final_train_data)
    
    # Use json.dumps to generate the formatted JSON string
    # indent=4 makes the output readable, which is helpful for training data.
    json_string = json.dumps(json_output_data, indent=4)
    
    # Print the resulting JSON string to the console
    print(json_string)

    # Optional: If you wanted to save it directly to a file:
    with open("mountain_ner_data.json", "w", encoding="utf-8") as f:
        json.dump(json_output_data, f, indent=4)