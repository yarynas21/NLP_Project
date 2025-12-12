import csv


def normalize_label(label):
    allowed_tags = {'B-PER', 'I-PER', 'B-LOC', 'I-LOC', 'B-ORG', 'I-ORG', 'O'}
    
    if label in allowed_tags:
        return label
    else:
        return 'O'


def convert_iob_to_sentences(input_file):
    sentences = []
    current_sentence_words = []
    current_sentence_labels = []
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            
            if not line:
                if current_sentence_words:
                    sentences.append((current_sentence_words, current_sentence_labels))
                    current_sentence_words = []
                    current_sentence_labels = []
                continue
            
            parts = line.split()
            if len(parts) >= 2:
                word = ' '.join(parts[:-1])
                label = parts[-1]
                
                normalized_label = normalize_label(label)
                
                current_sentence_words.append(word)
                current_sentence_labels.append(normalized_label)
            elif len(parts) == 1:
                current_sentence_words.append(parts[0])
                current_sentence_labels.append('O')
    
    if current_sentence_words:
        sentences.append((current_sentence_words, current_sentence_labels))
    
    return sentences


def save_to_csv(sentences, output_file='output.csv'):
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        
        writer.writerow(['sentence_words', 'sentence_labels'])
        
        for words, labels in sentences:
            words_str = str(words)
            labels_str = str(labels)
            writer.writerow([words_str, labels_str])


if __name__ == "__main__":
    input_file1 = "train.iob"
    input_file2 = "test.iob"
    output_file = "output.csv"
    
    all_sentences = []
    
    print(f"Читаю файл 1: {input_file1}")
    sentences1 = convert_iob_to_sentences(input_file1)
    print(f"  Знайдено {len(sentences1)} речень")
    all_sentences.extend(sentences1)
    
    print(f"Читаю файл 2: {input_file2}")
    sentences2 = convert_iob_to_sentences(input_file2)
    print(f"  Знайдено {len(sentences2)} речень")
    all_sentences.extend(sentences2)
    
    print(f"\nВсього речень: {len(all_sentences)}")
    print(f"Зберігаю результати у файл: {output_file}")
    save_to_csv(all_sentences, output_file)
    
    print("\nПерші 3 речення:")
    for i in range(min(3, len(all_sentences))):
        words, labels = all_sentences[i]
        print(f"\nРечення {i+1}:")
        print(f"  Слова ({len(words)}): {words[:10]}{'...' if len(words) > 10 else ''}")
        print(f"  Лейбли ({len(labels)}): {labels[:10]}{'...' if len(labels) > 10 else ''}")
    
    print("\nГотово!")
