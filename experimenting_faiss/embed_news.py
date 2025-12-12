"""
Script to embed news articles from train_large.csv into FAISS index
"""
import os
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from tqdm import tqdm
from rich.console import Console
from dotenv import load_dotenv
import gc

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

console = Console()

# Configuration
CSV_FILE = "train_large.csv"
CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
MIN_CHUNK_SIZE = 50  # Minimum chunk size (excluding title) to avoid tiny chunks
BATCH_SIZE = 2000
EMBEDDING_MODEL = "text-embedding-3-small"  # OpenAI embedding model
INDEX_DIR = "faiss_index_news"

def create_documents_from_news(df_batch):
    """Creates Document objects from news, splitting long texts into chunks"""
    documents = []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n", ". ", " ", ""]
    )

    for _, row in df_batch.iterrows():
        news_id = str(row['Id'])
        title = str(row['title'])
        text = str(row['text'])
        source = str(row['source'])

        # Always use text splitter for consistent chunking
        chunks = text_splitter.split_text(text)
        
        # Filter and merge tiny chunks with previous ones
        filtered_chunks = []
        for chunk in chunks:
            if len(chunk.strip()) < MIN_CHUNK_SIZE:
                # Merge tiny chunk with previous one if exists
                if filtered_chunks:
                    filtered_chunks[-1] += " " + chunk.strip()
                # Otherwise skip if it's the first chunk (shouldn't happen, but just in case)
            else:
                filtered_chunks.append(chunk)
        
        # Update total_chunks count after filtering
        total_chunks = len(filtered_chunks)

        for idx, chunk in enumerate(filtered_chunks):
            page_content = f"{title}\n\n{chunk}"

            doc = Document(
                page_content=page_content,
                metadata={
                    "news_id": news_id,
                    "title": title,
                    "source": source,
                    "chunk_index": idx,
                    "total_chunks": total_chunks,
                    "chunk_length": len(page_content)
                }
            )
            documents.append(doc)
    
    return documents

def embed_news_csv():
    """Main embedding process"""
    console.print("[cyan][INFO][/cyan] Starting news embedding from train_large.csv\n")
    
    console.print(f"[cyan][INFO][/cyan] Loading embedding model: {EMBEDDING_MODEL}...")
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=api_key)
    console.print("[green][OK][/green] Model loaded!\n")
    
    vector_store = None
    if os.path.exists(INDEX_DIR):
        console.print(f"[cyan][INFO][/cyan] Found existing index at {INDEX_DIR}")
        response = input("Overwrite? (y/n): ").strip().lower()
        if response == 'y':
            console.print("[cyan][INFO][/cyan] Creating new index...")
        else:
            console.print("[cyan][INFO][/cyan] Loading existing index...")
            try:
                vector_store = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
                console.print("[green][OK][/green] Index loaded!")
            except Exception as e:
                console.print(f"[yellow][WARN][/yellow] Loading error: {e}")
                console.print("[cyan][INFO][/cyan] Creating new index...")
                vector_store = None
    else:
        console.print("[cyan][INFO][/cyan] Creating new index...")
    
    console.print(f"\n[cyan][INFO][/cyan] Reading CSV file: {CSV_FILE}")
    df_temp = pd.read_csv(CSV_FILE, usecols=['Id'])
    total_rows = len(df_temp)
    console.print(f"[cyan][INFO][/cyan] Total news: {total_rows:,}\n")
    
    chunk_iter = pd.read_csv(CSV_FILE, chunksize=BATCH_SIZE)
    total_batches = (total_rows // BATCH_SIZE) + 1
    
    total_documents = 0
    batch_num = 0
    
    try:
        for df_batch in tqdm(chunk_iter, desc="Processing batches", total=total_batches):
            batch_num += 1
            
            documents = create_documents_from_news(df_batch)
            
            if not documents:
                continue
            
            if vector_store is None:
                console.print(f"\n[cyan][INFO][/cyan] Creating FAISS index from first batch ({len(documents)} chunks)...")
                vector_store = FAISS.from_documents(documents, embeddings)
                console.print("[green][OK][/green] Index created!")
            else:
                console.print(f"\n[cyan][INFO][/cyan] Adding batch {batch_num} ({len(documents)} chunks) to index...")
                vector_store.add_documents(documents)
            
            total_documents += len(documents)
            
            if batch_num % 10 == 0:
                console.print(f"[cyan][INFO][/cyan] Intermediate save ({total_documents:,} chunks)...")
                vector_store.save_local(INDEX_DIR)
                console.print("[green][OK][/green] Saved!")
            
            del documents
            gc.collect()
        
        console.print("\n[cyan][INFO][/cyan] Final save...")
        vector_store.save_local(INDEX_DIR)
        console.print(f"[green][OK][/green] Index saved to {INDEX_DIR}!")
        
        console.print("\n" + "="*80)
        console.print("[cyan]STATISTICS[/cyan]")
        console.print("="*80)
        console.print(f"Total news processed: {total_rows:,}")
        console.print(f"Total chunks created: {total_documents:,}")
        console.print(f"Average chunks per news: {total_documents/total_rows:.2f}")
        console.print(f"Index saved to: {INDEX_DIR}")
        console.print("="*80)
        
    except KeyboardInterrupt:
        console.print("\n\n[yellow][WARN][/yellow] Process interrupted by user")
        if vector_store is not None:
            console.print("[cyan][INFO][/cyan] Saving current state...")
            vector_store.save_local(INDEX_DIR)
            console.print(f"[green][OK][/green] Index saved to {INDEX_DIR}")
            console.print(f"[cyan][INFO][/cyan] Processed {batch_num} batches, created {total_documents:,} chunks")
        return
    except Exception as e:
        console.print(f"\n[red][ERROR][/red] Error: {e}")
        if vector_store is not None:
            console.print("[cyan][INFO][/cyan] Attempting to save current state...")
            try:
                vector_store.save_local(INDEX_DIR)
                console.print(f"[green][OK][/green] Index saved to {INDEX_DIR}")
            except Exception:
                console.print("[yellow][WARN][/yellow] Failed to save index")
        raise

if __name__ == "__main__":
    embed_news_csv()
