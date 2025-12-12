"""
RAG (Retrieval-Augmented Generation) module for news articles search
"""
import os
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from rich.console import Console
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

console = Console()
INDEX_DIR = "faiss_index_news"
embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)

if os.path.exists(INDEX_DIR):
    console.print("[cyan][INFO][/cyan] Loading FAISS news index...")
    try:
        vector_store = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
        console.print("[green][OK][/green] News index loaded!")
    except Exception as e:
        console.print(f"[yellow][WARN][/yellow] Error loading FAISS index: {e}")
        console.print("[red][ERROR][/red] News index not found! Run embed_news.py first")
        raise
else:
    console.print("[red][ERROR][/red] News index not found! Run embed_news.py first")
    raise FileNotFoundError(f"Index {INDEX_DIR} not found. Run embed_news.py to create the index.")

retriever = vector_store.as_retriever(search_kwargs={"k": 3})

_last_rag_metadata = []

def rag_tool_function(query: str, store_metadata: bool = True) -> str:
    """Retrieves relevant documents from the knowledge base
    
    Args:
        query: Search query
        store_metadata: If True, stores metadata in global variable for retrieval
    """
    global _last_rag_metadata
    docs = retriever.invoke(query)
    
    # Зберігаємо метадані для подальшого використання
    if store_metadata:
        _last_rag_metadata = []
        for doc in docs:
            metadata = doc.metadata.copy() if doc.metadata else {}
            source_data = {
                "content": doc.page_content,
                "title": metadata.get("title", "Unknown"),
                "source": metadata.get("source", "Unknown"),
                "news_id": metadata.get("news_id", "Unknown"),
                "chunk_index": metadata.get("chunk_index", 0),
                "total_chunks": metadata.get("total_chunks", 1)
            }
            _last_rag_metadata.append(source_data)
    
    context = "\n\n".join([doc.page_content for doc in docs])
    return f"Relevant information from knowledge base:\n\n{context}\n\nUse this information to answer the user's question: {query}"

def get_last_rag_metadata():
    """Returns the metadata from the last RAG query"""
    return _last_rag_metadata.copy() if _last_rag_metadata else []

console.print("[green][OK][/green] RAG initialized successfully!")
