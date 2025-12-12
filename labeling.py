"""
Helper functions for NER labeling and formatting
"""
from typing import List, Dict, Any


def convert_to_ner_format(text: str, entities: List[Dict[str, Any]], id2label: Dict[int, str]) -> List[tuple]:
    """
    Converts text with entities to NER-labeled format (word, label).
    
    Args:
        text: Original text
        entities: List of entity dictionaries with 'start', 'end', 'word', 'entity_group', 'score'
        id2label: Mapping from label IDs to IOB labels (e.g., {1: "B-PER", 2: "I-PER"})
    
    Returns:
        List of tuples (word, label) for each token in the text
    """
    entity_map = {}
    label_map = {
        'LABEL_1': 1,
        'LABEL_2': 2,
        'LABEL_3': 3,
        'LABEL_4': 4,
        'LABEL_5': 5,
        'LABEL_6': 6,
    }
    
    sorted_entities = sorted(entities, key=lambda x: x.get('start', 0))
    
    for ent in sorted_entities:
        raw_label = ent.get('entity_group', '')
        label_id = label_map.get(raw_label, 0)
        if label_id == 0:
            continue
        
        start = ent.get('start', 0)
        end = ent.get('end', 0)
        
        for pos in range(start, end):
            if pos not in entity_map:
                if pos == start:
                    entity_map[pos] = id2label.get(label_id, 'O')
                else:
                    if label_id in [1, 2]:
                        entity_map[pos] = id2label.get(2, 'I-PER')
                    elif label_id in [3, 4]: 
                        entity_map[pos] = id2label.get(4, 'I-ORG')
                    elif label_id in [5, 6]:
                        entity_map[pos] = id2label.get(6, 'I-LOC')
                    else:
                        entity_map[pos] = 'O'
    
    result = []
    import re
    words = re.findall(r'\S+', text)
    current_pos = 0
    
    for word in words:
        word_start = text.find(word, current_pos)
        if word_start == -1:
            word_start = current_pos
        
        word_end = word_start + len(word)
        current_pos = word_end
        
        word_label = 'O'
        if word_start in entity_map:
            word_label = entity_map[word_start]
        else:
            for pos in range(word_start, min(word_end, len(text))):
                if pos in entity_map:
                    word_label = entity_map[pos]
                    break
        
        result.append((word, word_label))
    
    return result

