# AI Conversational Assistant з NER та RAG

Розумний AI-асистент на базі LangChain, який поєднує розпізнавання іменованих сутностей (NER) для українського тексту та пошук по базі знань новинних статей (RAG - Retrieval-Augmented Generation).

## 🎯 Основні можливості

- **🇺🇦 Український NER**: Автоматичне витягування людей (PER), організацій (ORG) та локацій (LOC) з українського тексту
- **📚 RAG пошук**: Семантичний пошук по базі новинних статей з використанням FAISS векторного сховища
- **🤖 Інтелектуальний агент**: LangChain агент, який автоматично вибирає потрібний інструмент (NER або RAG) залежно від запиту користувача
- **🌐 Веб-інтерфейс**: Streamlit додаток з візуалізацією результатів NER та джерел RAG
- **💻 CLI інтерфейс**: Командний рядок для швидкого тестування

## 📁 Структура проекту

```
nlp_project/
├── agent.py                      # Основний LangChain агент з CLI інтерфейсом
├── app.py                        # Streamlit веб-інтерфейс
├── rag.py                        # RAG модуль для пошуку новин
├── inference_ukr.py              # Український NER inference модуль
├── labeling.py                   # Конвертація результатів NER у формат IOB
├── requirements.txt              # Залежності Python
├── questions.json                # Тестові запитання для оцінки
├── retrieval_logs.json           # Логи оцінки retrieval
├── rag_llm_judge_results.json   # Результати оцінки LLM judge
│
├── experimenting_faiss/         # Скрипти для роботи з FAISS
│   ├── embed_news.py            # Створення FAISS індексу з новин
│   └── inspect_faiss.py         # Утиліта для перевірки індексу
│
├── faiss_index_news/            # FAISS індекс (створюється після embed_news.py)
│   ├── index.faiss
│   └── index.pkl
│
├── dataset_preprocess/          # Обробка датасету
│   ├── convert_iob.py
│   ├── preprocess_data.ipynb
│   ├── train.iob
│   └── test.iob
│
├── notebooks/                   # Jupyter ноутбуки для навчання моделей
│   ├── bilstm-crf.ipynb
│   └── final-ner-model.ipynb
│
└── test_*.py                    # Тестові скрипти
    ├── test_retrieve.py         # Оцінка retrieval системи
    ├── test_llm.py              # Оцінка LLM judge
    └── test_inference.py        # Тестування NER inference
```

## 🚀 Встановлення

### 1. Клонування та налаштування середовища

```bash
git clone <repository-url>
cd nlp_project
python3.13 -m venv venv
source venv/bin/activate  # На macOS/Linux
# або
venv\Scripts\activate     # На Windows
```

### 2. Встановлення залежностей

```bash
pip install -r requirements.txt
```

### 3. Налаштування змінних оточення

Створіть файл `.env` в корені проекту:

```bash
OPENAI_API_KEY=your_openai_api_key_here
```

**Примітка**: Проект використовує OpenAI API для:
- LLM агента (`gpt-4o-mini`)
- Embeddings (`text-embedding-3-small`)

### 4. Створення FAISS індексу

Перед використанням RAG необхідно створити FAISS індекс з новинних статей:

```bash
python3 experimenting_faiss/embed_news.py
```

Цей скрипт:
- Читає новини з `train_large.csv`
- Розбиває статті на чанки (700 символів, перекриття 100)
- Створює embeddings за допомогою OpenAI `text-embedding-3-small`
- Зберігає індекс у `faiss_index_news/`

**⚠️ Увага**: Для великих датасетів (600k+ статей) це може зайняти кілька годин.

## 💻 Використання

### Веб-інтерфейс (Streamlit)

```bash
streamlit run app.py
```

Потім відкрийте `http://localhost:8501` у браузері.

**Можливості веб-інтерфейсу:**
- 💬 Чат з AI агентом
- 🎨 Візуальне виділення сутностей (PER, ORG, LOC) кольорами
- 📊 Структурований вивід сутностей за типами
- 📥 Експорт результатів NER у CSV формат
- 📚 Відображення джерел RAG з цитатами та метаданими

### Командний рядок (CLI)

```bash
python3 agent.py
```

**Можливості CLI:**
- Інтерактивний чат з агентом
- Відображення використаних інструментів
- Логування історії розмови у `chat_history.log`
- Кольорове форматування виводу (Rich)

## 🔧 Як це працює

### NER Tool (ukrainian_ner)

**Коли використовується:**
- Користувач надає український текст
- Користувач явно просить витягти сутності (використовує слова типу "витягни", "знайди", "визнач")

**Технічні деталі:**
- Модель: `savkivyaryna21/nlp_ner_model` (fine-tuned XLM-RoBERTa)
- Типи сутностей: PER (люди), ORG (організації), LOC (локації)
- Поріг впевненості: 0.7
- Формат виводу: `People: ...; Organizations: ...; Locations: ...`

### RAG Tool (rag)

**Коли використовується (ОБОВ'ЯЗКОВО):**
- Будь-які запитання про новини, поточні події, історичні події
- Організації, країни, політичні об'єднання (ОБСЄ, ООН, НАТО, ЄС тощо)
- Конкретні дати, роки, часові періоди
- Запитання типу "Хто", "Коли", "Що сталося", "Яка країна" про події/організації

**Технічні деталі:**
- Embedding модель: `text-embedding-3-small` (OpenAI)
- Векторне сховище: FAISS
- Кількість результатів: 3 найрелевантніші чанки
- Формат чанку: `Заголовок\n\nТекст чанку...`

**Важливо**: Агент ОБОВ'ЯЗКОВО використовує RAG tool для питань про новини/події/організації, а не відповідає з загальних знань.

### Агент

- **LLM**: `gpt-4o-mini` (OpenAI)
- **Температура**: 0.1 (для більш детермінованих відповідей)
- **Інструменти**: `ukrainian_ner`, `rag`
- **Історія розмови**: Зберігає до 20 останніх повідомлень

Агент автоматично:
1. Аналізує запит користувача
2. Вибирає відповідний інструмент (або відповідає без інструментів)
3. Форматує відповідь на основі результатів

## ⚙️ Конфігурація

### Налаштування embeddings

У `experimenting_faiss/embed_news.py`:
- `CHUNK_SIZE = 700` - Максимальний розмір чанку в символах
- `CHUNK_OVERLAP = 100` - Перекриття між чанками
- `BATCH_SIZE = 2000` - Кількість новин, що обробляються за раз
- `EMBEDDING_MODEL = "text-embedding-3-small"` - Модель для embeddings
- `MIN_CHUNK_SIZE = 50` - Мінімальний розмір чанку (фільтрує дуже маленькі чанки)

### Налаштування RAG

У `rag.py`:
- `search_kwargs={"k": 3}` - Кількість чанків для отримання
- `INDEX_DIR = "faiss_index_news"` - Директорія з індексом

### Налаштування NER

У `inference_ukr.py`:
- `model_path = "savkivyaryna21/nlp_ner_model"` - Шлях до моделі
- `threshold = 0.7` - Поріг впевненості для фільтрації сутностей

У `app.py`:
- `SCORE_THRESHOLD = 0.7` - Поріг для відображення сутностей у веб-інтерфейсі

### Налаштування агента

У `agent.py`:
- `model="gpt-4o-mini"` - Модель LLM
- `temperature=0.1` - Температура генерації
- `system_prompt` - Системний промпт з правилами використання інструментів

## 📊 Формат даних

### Вхідний CSV (`train_large.csv`)

Очікувані колонки:
- `Id` - ID новинної статті
- `title` - Заголовок статті
- `text` - Текст статті
- `source` - Ідентифікатор джерела

### Формат чанку

```
Заголовок статті

Текст чанку...
```

Метадані чанку:
- `news_id` - ID оригінальної новини
- `title` - Заголовок
- `source` - Джерело
- `chunk_index` - Індекс чанку (починається з 0)
- `total_chunks` - Загальна кількість чанків у статті
- `chunk_length` - Довжина чанку в символах

### Формат результатів NER

**Структурований вивід:**
```
People: Іван Петренко, Марія Коваленко
Organizations: МВС України, ООН
Locations: Київ, Львів
```

**IOB формат (для експорту CSV):**
```
слово1, O
Іван, B-PER
Петренко, I-PER
слово2, O
...
```

## 🧪 Тестування та оцінка

### Тестування retrieval системи

```bash
python3 test_retrieve.py
```

Оцінює:
- MRR (Mean Reciprocal Rank)
- Recall@K
- Зберігає логи у `retrieval_logs.json`

### Тестування LLM judge

```bash
python3 test_llm.py
```

Оцінює якість відповідей агента:
- Використовує `gpt-4o-mini` як judge
- Порівнює відповіді з еталонними
- Зберігає результати у `rag_llm_judge_results.json`

### Тестування NER inference

```bash
python3 test_inference.py
```

Тестує роботу NER моделі на прикладах.

## 🐛 Вирішення проблем

### Помилка: Index not found

**Проблема**: `FileNotFoundError: Index faiss_index_news not found`

**Рішення**: Запустіть `python3 experimenting_faiss/embed_news.py` для створення індексу.

### Помилка: Out of memory

**Проблема**: Не вистачає пам'яті під час створення індексу

**Рішення**: Зменште `BATCH_SIZE` у `embed_news.py` (наприклад, до 1000 або 500).

### Помилка: Quota exceeded / 429

**Проблема**: Перевищено ліміт API запитів

**Рішення**:
1. Зачекайте 24 години для скидання денного ліміту
2. Перевірте використання: https://platform.openai.com/usage
3. Розгляньте оновлення API плану
4. Для embeddings можна використати локальну модель (наприклад, `sentence-transformers`)

### Помилка: torch.classes RuntimeError

**Проблема**: Помилки з `torch.classes` у Streamlit

**Рішення**: Це відома проблема з Streamlit та PyTorch. Код вже містить фільтри для ігнорування цих помилок. Якщо вони все ще з'являються, вони не впливають на роботу додатку.

### Помилка: Model not found

**Проблема**: NER модель не завантажується

**Рішення**: Переконайтеся, що модель `savkivyaryna21/nlp_ner_model` доступна на HuggingFace. Можливо, потрібен доступ до приватного репозиторію.

## 📝 Логування

- **CLI**: Історія розмови зберігається у `chat_history.log`
- **Retrieval**: Логи оцінки у `retrieval_logs.json`
- **LLM Judge**: Результати оцінки у `rag_llm_judge_results.json`

## 🔐 Безпека

- **API ключі**: Ніколи не комітьте `.env` файл у Git
- **Додайте до `.gitignore`**:
  ```
  .env
  venv/
  __pycache__/
  *.log
  faiss_index_news/
  *.csv
  ```

## 📚 Залежності

Основні бібліотеки:
- `langchain` - Фреймворк для створення агентів
- `langchain-openai` - Інтеграція з OpenAI
- `langchain-community` - Додаткові компоненти (FAISS)
- `streamlit` - Веб-інтерфейс
- `transformers` - NER модель
- `torch` - PyTorch для NER
- `faiss-cpu` - Векторне сховище
- `rich` - Кольоровий вивід у CLI

Повний список див. у `requirements.txt`.

## 🎓 Навчання моделей

Моделі NER навчалися окремо (див. `notebooks/`):
- `bilstm-crf.ipynb` - Навчання BiLSTM-CRF моделі
- `final-ner-model.ipynb` - Фінальна модель

Модель доступна на HuggingFace: `savkivyaryna21/nlp_ner_model`
