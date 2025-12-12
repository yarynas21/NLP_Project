"""
Ukrainian Named Entity Recognition (NER) inference module
Extracts named entities (people, organizations, locations, etc.) from Ukrainian text
"""
from transformers import pipeline, AutoModelForTokenClassification, AutoTokenizer
from typing import Dict, List, Tuple, Any

model_path = "savkivyaryna21/nlp_ner_model"

model = AutoModelForTokenClassification.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

ner_pipeline = pipeline(
    "ner",
    model=model,
    tokenizer=tokenizer,
    aggregation_strategy="simple"
)

LABEL_TO_ENTITY_TYPE = {
    'LABEL_1': 'PER',
    'LABEL_2': 'PER',
    'LABEL_3': 'ORG',
    'LABEL_4': 'ORG',
    'LABEL_5': 'LOC',
    'LABEL_6': 'LOC',
}

ID_TO_IOB_LABEL = {
    0: "O",
    1: "B-PER",
    2: "I-PER",
    3: "B-ORG",
    4: "I-ORG",
    5: "B-LOC",
    6: "I-LOC",
}

def extract_entities(sentence: str, threshold: float = 0.7) -> Dict[str, List[Dict[str, Any]]]:
    """
    Extracts all entity types from Ukrainian text
    
    Args:
        sentence: Input text to analyze
        threshold: Confidence threshold for filtering entities (default: 0.7)
    
    Returns:
        Dictionary with entity types as keys and lists of entities as values
        Example: {
            'PER': [{'entity': 'Іван', 'score': 0.95}, ...],
            'ORG': [{'entity': 'МВС', 'score': 0.88}, ...],
            'LOC': [{'entity': 'Київ', 'score': 0.92}, ...]
        }
    """
    results = ner_pipeline(sentence)
    
    entities_by_type = {}
    
    for entity in results:
        label = entity['entity_group']
        entity_type = LABEL_TO_ENTITY_TYPE.get(label)
        
        if entity_type and entity['score'] >= threshold:
            if entity_type not in entities_by_type:
                entities_by_type[entity_type] = []
            
            entities_by_type[entity_type].append({
                'entity': entity['word'],
                'score': entity['score'],
                'start': entity.get('start', 0),
                'end': entity.get('end', 0)
            })
    
    return entities_by_type


def filter_entities(entities: List[Dict[str, Any]], threshold: float = 0.7) -> List[str]:
    """
    Filters entities by confidence threshold and returns only entity names
    
    Args:
        entities: List of entity dictionaries with 'entity' and 'score' keys
        threshold: Confidence threshold
    
    Returns:
        List of entity names (strings)
    """
    filtered_entities = [
        entity['entity'] for entity in entities 
        if entity.get('score', 0) > threshold
    ]
    return filtered_entities

def format_ner_output_all_types(sentence: str, threshold: float = 0.7) -> str:
    """
    Formats NER output with all entity types
    
    Args:
        sentence: Input text to analyze
        threshold: Confidence threshold
    
    Returns:
        Formatted string with all entity types
    """
    entities = extract_entities(sentence, threshold)
    
    if not entities:
        return "No entities found."
    
    result_parts = []
    type_names = {
        'PER': 'People',
        'ORG': 'Organizations',
        'LOC': 'Locations',
    }
    
    for entity_type, entity_list in entities.items():
        filtered = filter_entities(entity_list, threshold)
        if filtered:
            type_name = type_names.get(entity_type, entity_type)
            result_parts.append(f"{type_name}: {', '.join(filtered)}")
    
    return "; ".join(result_parts) if result_parts else "No entities found."
