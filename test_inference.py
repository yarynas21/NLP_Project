from inference_ukr import extract_entities, format_ner_output_all_types

test_text = """
Український президент Володимир Зеленський провів зустріч з представниками МВС України.
Міністр внутрішніх справ Денис Монастирський обговорив питання безпеки в Києві та Львові.
Організація НАТО підтримує Україну в боротьбі з агресією.
"""

if __name__ == "__main__":
    print("=" * 60)
    print("Тест inference_ukr.py")
    print("=" * 60)
    
    print("\n1. Використання extract_entities (всі типи):")
    print("-" * 60)
    entities = extract_entities(test_text, threshold=0.5)
    for entity_type, entity_list in entities.items():
        print(f"\n{entity_type}:")
        for ent in entity_list:
            print(f"  - {ent['entity']} (score: {ent['score']:.3f})")
  
    print("\n\n3. Використання format_ner_output_all_types (всі типи):")
    print("-" * 60)
    result_all = format_ner_output_all_types(test_text, threshold=0.5)
    print(result_all)
    
    print("\n" + "=" * 60)

