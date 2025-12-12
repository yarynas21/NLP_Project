import os
import json
from dotenv import load_dotenv
from tqdm import tqdm

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from rich.console import Console


INDEX_DIR = "faiss_index_news"
EVAL_FILE = "questions.json"
LOG_FILE = "retrieval_logs.json"


def load_eval_data(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_retriever(
    retriever,
    eval_data,
    k: int = 10,
    article_id_key: str = "news_id",
    log_path: str | None = None,
):
    total_queries = 0
    mrr_sum = 0.0
    recall_sum = 0.0

    logs = []

    for example in tqdm(eval_data, desc="Evaluating retrieval"):
        question = example["question"]
        gold_ids = {str(aid) for aid in example["article_ids"]}

        docs = retriever.invoke(question)
        docs = docs[:k]

        ranked_article_ids = []
        ranked_docs_meta = []
        seen = set()


        for doc in docs:
            meta = doc.metadata or {}
            art_id = meta.get(article_id_key) or meta.get("article_id") or meta.get("source")
            if art_id is None:
                continue
            art_id = str(art_id)
            if art_id not in seen:
                seen.add(art_id)
                ranked_article_ids.append(art_id)
                ranked_docs_meta.append(meta)


        rr = 0.0
        first_rel_rank = None
        for rank, art_id in enumerate(ranked_article_ids, start=1):
            if art_id in gold_ids:
                rr = 1.0 / rank
                first_rel_rank = rank
                break


        retrieved_relevant = sum(1 for aid in gold_ids if aid in ranked_article_ids)
        recall = retrieved_relevant / len(gold_ids) if gold_ids else 0.0

        mrr_sum += rr
        recall_sum += recall
        total_queries += 1

        per_query_log = {
            "question": question,
            "gold_article_ids": list(gold_ids),
            "retrieved": [],
            "rr": rr,
            "recall": recall,
        }

        for rank, (art_id, meta) in enumerate(
            zip(ranked_article_ids, ranked_docs_meta), start=1
        ):
            per_query_log["retrieved"].append(
                {
                    "rank": rank,
                    "article_id": art_id,
                    "title": meta.get("title"),
                    "is_relevant": art_id in gold_ids,
                }
            )

        logs.append(per_query_log)


    if log_path is not None:
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(logs, f, ensure_ascii=False, indent=2)

    return {
        f"MRR@{k}": mrr_sum / total_queries,
        f"Recall@{k}": recall_sum / total_queries,
    }


if __name__ == "__main__":
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")

    console = Console()

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
    vector_store = FAISS.load_local(
        INDEX_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    eval_data = load_eval_data(EVAL_FILE)

    metrics = evaluate_retriever(
        retriever,
        eval_data,
        k=10,
        article_id_key="news_id",
        log_path=LOG_FILE,
    )

    console.rule("[bold green]Retrieval evaluation")
    console.print(metrics)
    console.print(f"[bold blue]Logs saved to:[/bold blue] {LOG_FILE}")
