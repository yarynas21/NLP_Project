"""
Streamlit web interface for the AI agent
"""
import warnings
import streamlit as st
from dotenv import load_dotenv
import re
import pandas as pd
from io import StringIO
import sys
import logging

# Ігноруємо помилки torch.classes та Streamlit watcher
import os
os.environ["STREAMLIT_LOGGER_LEVEL"] = "error"

logging.getLogger("streamlit.watcher.local_sources_watcher").setLevel(logging.CRITICAL)
logging.getLogger("streamlit.watcher").setLevel(logging.CRITICAL)

# Фільтр для ігнорування RuntimeError з torch.classes
class TorchErrorFilter(logging.Filter):
    def filter(self, record):
        msg = str(record.getMessage())
        if any(keyword in msg for keyword in [
            "torch.classes", 
            "Tried to instantiate class", 
            "Examining the path of torch.classes",
            "__path__._path"
        ]):
            return False
        return True

# Застосовуємо фільтр
torch_filter = TorchErrorFilter()
logging.getLogger().addFilter(torch_filter)

# Ігноруємо warnings (RuntimeError не є Warning, тому фільтруємо через stderr)
warnings.filterwarnings("ignore", message=".*torch.classes.*")
warnings.filterwarnings("ignore", message=".*Examining the path of torch.classes.*")
warnings.filterwarnings("ignore", message=".*__path__._path.*")

# Приховуємо помилки torch.classes в stderr
_original_stderr = sys.stderr
class FilteredStderr:
    def write(self, message):
        if any(keyword in message for keyword in [
            "torch.classes",
            "Tried to instantiate class",
            "Examining the path of torch.classes",
            "__path__._path",
            "RuntimeError: Tried to instantiate class"
        ]):
            return
        _original_stderr.write(message)
    
    def flush(self):
        _original_stderr.flush()

sys.stderr = FilteredStderr()

try:
    from langchain.utils.deprecation import LangChainDeprecationWarning
except ImportError:
    LangChainDeprecationWarning = DeprecationWarning
warnings.filterwarnings("ignore", category=LangChainDeprecationWarning)

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from agent import agent, extract_text_from_content, get_rag_sources
from inference_ukr import ner_pipeline, LABEL_TO_ENTITY_TYPE, ID_TO_IOB_LABEL
from labeling import convert_to_ner_format
from rag import get_last_rag_metadata, rag_tool_function

load_dotenv()

if "chat_history_messages" not in st.session_state:
    st.session_state.chat_history_messages = []

if "ner_results" not in st.session_state:
    st.session_state.ner_results = {}  # Store NER results: {message_index: {text, entities}}

SCORE_THRESHOLD = 0.7

highlight_colors = {
    "PER": "#ffd8d8",
    "ORG": "#d8eafd",
    "LOC": "#d8fdd8",
}

def highlight_text(text, entities):
    """Highlights entities in text with colored spans"""
    entities = sorted(entities, key=lambda x: x.get('start', 0), reverse=True)
    for ent in entities:
        raw_label = ent.get('entity_group', '')
        label = LABEL_TO_ENTITY_TYPE.get(raw_label)
        if not label or ent.get('score', 0) < SCORE_THRESHOLD:
            continue
        color = highlight_colors.get(label, '#eeeeee')
        start = ent.get('start', 0)
        end = ent.get('end', 0)
        word = text[start:end]
        score = ent.get('score', 0)
        span = f'<span title="Score: {score:.2f}" style="background-color:{color}; padding:2px 4px; border-radius:4px">{word}</span>'
        text = text[:start] + span + text[end:]
    return text

def check_ner_tool_used(messages):
    """Check if ukrainian_ner tool was used in the messages"""
    for msg in messages:
        if isinstance(msg, ToolMessage):
            tool_name = getattr(msg, 'name', '')
            if tool_name == 'ukrainian_ner':
                return True
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            for tool_call in msg.tool_calls:
                if isinstance(tool_call, dict):
                    tool_name = tool_call.get('name', tool_call.get('function', {}).get('name', ''))
                else:
                    tool_name = getattr(tool_call, 'name', '')
                if tool_name == 'ukrainian_ner':
                    return True
        if hasattr(msg, 'additional_kwargs'):
            if 'tool_calls' in msg.additional_kwargs:
                for tc in msg.additional_kwargs['tool_calls']:
                    tool_name = tc.get('function', {}).get('name', '')
                    if tool_name == 'ukrainian_ner':
                        return True
    return False

def check_rag_tool_used(messages):
    """Check if rag tool was used in the messages"""
    for msg in messages:
        if isinstance(msg, ToolMessage):
            tool_name = getattr(msg, 'name', '')
            if tool_name == 'rag':
                return True
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            for tool_call in msg.tool_calls:
                if isinstance(tool_call, dict):
                    tool_name = tool_call.get('name', tool_call.get('function', {}).get('name', ''))
                else:
                    tool_name = getattr(tool_call, 'name', '')
                if tool_name == 'rag':
                    return True
        if hasattr(msg, 'additional_kwargs'):
            if 'tool_calls' in msg.additional_kwargs:
                for tc in msg.additional_kwargs['tool_calls']:
                    tool_name = tc.get('function', {}).get('name', '')
                    if tool_name == 'rag':
                        return True
    return False

def get_ner_input_text(messages, user_input):
    """Extract the input text that was sent to NER tool"""
    for i, msg in enumerate(messages):
        if isinstance(msg, ToolMessage) and getattr(msg, 'name', '') == 'ukrainian_ner':
            for j in range(i-1, -1, -1):
                prev_msg = messages[j]
                if isinstance(prev_msg, HumanMessage):
                    content = getattr(prev_msg, 'content', '')
                    if isinstance(content, str) and content.strip():
                        return content
                elif isinstance(prev_msg, AIMessage):
                    if hasattr(prev_msg, 'tool_calls') and prev_msg.tool_calls:
                        for tc in prev_msg.tool_calls:
                            if isinstance(tc, dict):
                                tool_name = tc.get('name', tc.get('function', {}).get('name', ''))
                            else:
                                tool_name = getattr(tc, 'name', '')
                            if tool_name == 'ukrainian_ner':
                                if isinstance(tc, dict):
                                    args = tc.get('args', {})
                                    if 'text' in args:
                                        return args['text']
                                return user_input
    return user_input

def get_rag_query_from_messages(messages):
    """Extract the query that was sent to RAG tool"""
    for i, msg in enumerate(messages):
        if isinstance(msg, ToolMessage) and getattr(msg, 'name', '') == 'rag':
            # Шукаємо попереднє AIMessage з tool_calls
            for j in range(i-1, -1, -1):
                prev_msg = messages[j]
                if isinstance(prev_msg, AIMessage):
                    if hasattr(prev_msg, 'tool_calls') and prev_msg.tool_calls:
                        for tc in prev_msg.tool_calls:
                            if isinstance(tc, dict):
                                tool_name = tc.get('name', tc.get('function', {}).get('name', ''))
                                if tool_name == 'rag':
                                    args = tc.get('args', {})
                                    if 'query' in args:
                                        return args['query']
                            else:
                                tool_name = getattr(tc, 'name', '')
                                if tool_name == 'rag':
                                    if hasattr(tc, 'args') and 'query' in tc.args:
                                        return tc.args['query']
    return None

def main():
    st.title("🤖 AI Conversational Assistant")
    st.write("🚀 Welcome! This assistant can extract named entities from Ukrainian text and answer questions using a knowledge base of news articles.")
    
    st.markdown("""
    <style>
    .badge {
      display: inline-block;
      padding: 3px 8px;
      margin-right: 10px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: bold;
    }
    .per { background-color: #ffd8d8; }
    .org { background-color: #d8eafd; }
    .loc { background-color: #d8fdd8; }
    /* Автоматичний скрол до низу після нового повідомлення */
    .element-container:last-child {
      scroll-margin-bottom: 100px;
    }
    </style>
    <div>
      <span class="badge per">PER = Person</span>
      <span class="badge org">ORG = Organization</span>
      <span class="badge loc">LOC = Location</span>
    </div>
    <script>
    // Автоматичний скрол до низу після нового повідомлення
    function scrollToBottom() {
      window.scrollTo({ top: document.body.scrollHeight, behavior: 'smooth' });
    }
    window.addEventListener('load', scrollToBottom);
    // Скрол після оновлення DOM
    if (window.MutationObserver) {
      const observer = new MutationObserver(function() {
        setTimeout(scrollToBottom, 100);
      });
      observer.observe(document.body, { childList: true, subtree: true });
    }
    </script>
    """, unsafe_allow_html=True)
    
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    user_input = st.chat_input("Enter your message")
    if user_input:
        with st.spinner("Thinking..."):
            try:
                messages = []
                for i in range(0, len(st.session_state.chat_history_messages), 2):
                    if i + 1 < len(st.session_state.chat_history_messages):
                        messages.append(HumanMessage(content=st.session_state.chat_history_messages[i]))
                        messages.append(AIMessage(content=st.session_state.chat_history_messages[i+1]))
                
                messages.append(HumanMessage(content=user_input))
                response = agent.invoke({"messages": messages})
                
                ner_used = False
                ner_text = None
                ner_entities = None
                rag_sources = None
                
                if isinstance(response, dict) and "messages" in response:
                    all_messages = response["messages"]
                    ner_used = check_ner_tool_used(all_messages)
                    rag_used = check_rag_tool_used(all_messages)
                    
                    # Отримуємо RAG метадані якщо RAG tool був використаний
                    if rag_used:
                        try:
                            # Спочатку спробуємо отримати метадані з глобальної змінної
                            rag_sources = get_last_rag_metadata()
                            
                            # Якщо метадані порожні, спробуємо витягнути query і викликати RAG знову
                            if not rag_sources or len(rag_sources) == 0:
                                rag_query = get_rag_query_from_messages(all_messages)
                                if rag_query:
                                    # Викликаємо RAG функцію знову для отримання метаданих
                                    rag_tool_function(rag_query, store_metadata=True)
                                    rag_sources = get_last_rag_metadata()
                                else:
                                    # Якщо не вдалося витягнути query, спробуємо через get_rag_sources
                                    rag_sources = get_rag_sources()
                        except Exception as e:
                            st.warning(f"Could not retrieve RAG sources: {str(e)}")
                            rag_sources = None
                    
                    if ner_used:
                        ner_text = get_ner_input_text(all_messages, user_input)
                        if ner_text:
                            try:
                                ner_entities = ner_pipeline(ner_text)
                                msg_index = len(st.session_state.chat_history_messages) // 2
                                st.session_state.ner_results[msg_index] = {
                                    'text': ner_text,
                                    'entities': ner_entities
                                }
                            except Exception as e:
                                st.warning(f"Error running NER: {str(e)}")
                                ner_entities = None
                        else:
                            ner_entities = None
                    else:
                        ner_entities = None
                    
                    for msg in reversed(all_messages):
                        if isinstance(msg, AIMessage):
                            response = extract_text_from_content(msg.content)
                            break
                    else:
                        if all_messages:
                            last_msg = all_messages[-1]
                            if hasattr(last_msg, "content"):
                                response = extract_text_from_content(last_msg.content)
                            else:
                                response = str(response)
                        else:
                            response = str(response)
                elif isinstance(response, dict) and "output" in response:
                    response = response["output"]
                else:
                    response = str(response)
            except Exception as e:
                error_str = str(e)
                if "RESOURCE_EXHAUSTED" in error_str or "429" in error_str or "quota" in error_str.lower():
                    response = (
                        "**ERROR: Quota Exceeded**\n\n"
                        "You've hit the daily limit (20 requests/day) for this model.\n\n"
                        "**Options:**\n"
                        "1. Wait 24 hours for daily reset\n"
                        "2. Try a different model (set GEMINI_MODEL in .env)\n"
                        "3. Check usage: https://ai.dev/usage?tab=rate-limit\n"
                        "4. Consider upgrading your API plan"
                    )
                else:
                    response = f"**ERROR:** {str(e)[:200]}"
            
            st.session_state.chat_history_messages.append(user_input)
            st.session_state.chat_history_messages.append(response)
            if len(st.session_state.chat_history_messages) > 20:
                st.session_state.chat_history_messages = st.session_state.chat_history_messages[-20:]
            
            # Додаємо повідомлення в кінець (найновіші внизу)
            st.session_state.chat_history.append({
                "role": "User",
                "text": user_input
            })
            st.session_state.chat_history.append({
                "role": "AI",
                "text": response,
                "ner_used": ner_used,
                "ner_text": ner_text,
                "ner_entities": ner_entities,
                "rag_sources": rag_sources
            })
            if len(st.session_state.chat_history) > 20:
                st.session_state.chat_history = st.session_state.chat_history[-20:]
    
    # Виводимо повідомлення в хронологічному порядку (старі вгорі, нові внизу)
    for i, item in enumerate(st.session_state.chat_history):
        if isinstance(item, dict):
            role = item.get("role", "")
            text = item.get("text", "")
            ner_used = item.get("ner_used", False)
            ner_text = item.get("ner_text")
            ner_entities = item.get("ner_entities")
            rag_sources = item.get("rag_sources")
        else:
            role = item[0] if len(item) > 0 else ""
            text = item[1] if len(item) > 1 else ""
            ner_used = item[2] if len(item) > 2 else False
            ner_text = item[3] if len(item) > 3 else None
            ner_entities = item[4] if len(item) > 4 else None
            rag_sources = item[5] if len(item) > 5 else None
        
        with st.chat_message("user" if role == "User" else "assistant"):
            # Відображаємо RAG джерела та цитати перед текстом відповіді
            if role == "AI" and rag_sources and len(rag_sources) > 0:
                st.markdown("**📚 Джерела інформації:**")
                for idx, source in enumerate(rag_sources, 1):
                    title = source.get('title', 'Без назви')
                    source_name = source.get('source', 'Невідомо')
                    with st.expander(f"📄 {title} ({source_name})", expanded=False):
                        # Відображаємо цитату
                        content = source.get('content', '')
                        # Розділяємо title та текст
                        if '\n\n' in content:
                            title_part, text_part = content.split('\n\n', 1)
                            st.markdown(f"**Заголовок:** {title_part}")
                            st.markdown(f"**Цитата:**")
                            # Показуємо повну цитату (без вкладених expanders)
                            st.markdown(f"> {text_part}")
                        else:
                            st.markdown(f"**Цитата:**")
                            # Показуємо повну цитату
                            st.markdown(f"> {content}")
                        
                        # Відображаємо метадані
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown(f"**Джерело:** {source_name}")
                            st.markdown(f"**ID новини:** {source.get('news_id', 'Невідомо')}")
                        with col2:
                            if source.get('total_chunks', 1) > 1:
                                st.markdown(f"**Чанк:** {source.get('chunk_index', 0) + 1} з {source.get('total_chunks', 1)}")
                st.markdown("---")
            
            if role == "AI" and ner_used and ner_entities and ner_text:
                st.subheader("🖊️ Highlighted Entities")
                valid_entities = [
                    e for e in ner_entities
                    if LABEL_TO_ENTITY_TYPE.get(e.get('entity_group', '')) and e.get('score', 0) >= SCORE_THRESHOLD
                ]
                
                if valid_entities:
                    highlighted_html = highlight_text(ner_text, valid_entities)
                    st.markdown(highlighted_html, unsafe_allow_html=True)
                    
                    col1, col2 = st.columns([3, 1])
                    with col2:
                        export_csv = st.checkbox("📥 Export CSV", key=f"export_{i}")
                    
                    if export_csv:
                        try:
                            labeled_results = convert_to_ner_format(ner_text, valid_entities, ID_TO_IOB_LABEL)
                            df_ner = pd.DataFrame(labeled_results, columns=['word', 'label'])
                            csv_buffer = StringIO()
                            df_ner.to_csv(csv_buffer, index=False)
                            st.download_button(
                                "⬇️ Download NER CSV",
                                csv_buffer.getvalue(),
                                file_name="ner_labeled_text.csv",
                                mime="text/csv",
                                key=f"download_{i}"
                            )
                        except Exception as e:
                            st.error(f"Error creating CSV: {str(e)}")
                
                st.subheader("📃 Structured Output")
                collected = [
                    (LABEL_TO_ENTITY_TYPE.get(ent.get('entity_group', '')), ent.get('start', 0), ent.get('word', ''))
                    for ent in valid_entities
                    if LABEL_TO_ENTITY_TYPE.get(ent.get('entity_group', ''))
                ]
                collected = sorted(collected, key=lambda x: x[1])
                
                grouped = {"PER": [], "ORG": [], "LOC": []}
                for label, _, word in collected:
                    clean_word = re.sub(r"^[^\w'ʼА-Яа-яІіЇїЄєҐґA-Za-z0-9]+|[^\w'ʼА-Яа-яІіЇїЄєҐґA-Za-z0-9]+$", "", word)
                    if clean_word and clean_word not in grouped[label]:
                        grouped[label].append(clean_word)
                
                for label, values in grouped.items():
                    st.markdown(f"**{label}**: {', '.join(values) if values else '–'}")
            
            st.markdown(text)
    
if __name__ == "__main__":
    main()
