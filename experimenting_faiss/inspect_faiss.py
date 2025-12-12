"""
Script to inspect chunks stored in FAISS index
"""
import os
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from rich.console import Console
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

console = Console()

# Load embeddings (same as in rag.py)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)

if not os.path.exists("faiss_index_news"):
    console.print("[red][ERROR][/red] FAISS index not found! Run embed_news.py first to create it.")
    exit(1)

console.print("[cyan][INFO][/cyan] Loading FAISS index...")
try:
    vector_store = FAISS.load_local("faiss_index_news", embeddings, allow_dangerous_deserialization=True)
    console.print("[green][OK][/green] FAISS index loaded successfully!\n")
except Exception as e:
    console.print(f"[red][ERROR][/red] Error loading FAISS index: {e}")
    exit(1)

# Get all documents from the vector store
print("=" * 80)
print("CHUNKS STORED IN FAISS INDEX")
print("=" * 80)

# Access the underlying documents
# In FAISS, documents are stored in the docstore
if hasattr(vector_store, 'docstore'):
    docstore = vector_store.docstore
    docs = list(docstore._dict.values())
    
    console.print(f"\n[cyan][INFO][/cyan] Total chunks: {len(docs)}\n")
    
    # Display each chunk
    for i, doc in enumerate(docs, 1):
        print(f"\n{'='*80}")
        print(f"CHUNK {i}/{len(docs)}")
        print(f"{'='*80}")
        
        content = doc.page_content
        
        print(f"\nFull Content ({len(content)} characters):")
        print("-" * 80)
        print(content)
        print("-" * 80)
        
        if doc.metadata:
            print("\nMetadata:")
            for key, value in doc.metadata.items():
                print(f"  {key}: {value}")
        print()
    
    # Summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    total_chars = sum(len(doc.page_content) for doc in docs)
    avg_chars = total_chars / len(docs) if docs else 0
    
    print(f"Total chunks: {len(docs)}")
    print(f"Total characters: {total_chars:,}")
    print(f"Average chunk size: {avg_chars:.0f} characters")
    print(f"Smallest chunk: {min(len(doc.page_content) for doc in docs) if docs else 0} characters")
    print(f"Largest chunk: {max(len(doc.page_content) for doc in docs) if docs else 0} characters")
    
    # Show unique metadata keys if any
    all_metadata_keys = set()
    for doc in docs:
        if doc.metadata:
            all_metadata_keys.update(doc.metadata.keys())
    
    if all_metadata_keys:
        print(f"\nMetadata keys found: {', '.join(all_metadata_keys)}")
    
else:
    console.print("[yellow][WARN][/yellow] Could not access docstore directly")
    console.print("[cyan][INFO][/cyan] Trying alternative method...")
    
    retriever = vector_store.as_retriever(search_kwargs={"k": 1000})
    console.print("\n[cyan][INFO][/cyan] Note: Using retriever method (may not show all chunks)")
    console.print("[cyan][INFO][/cyan] To see all chunks, the docstore method above is preferred.")

