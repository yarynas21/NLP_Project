import os
import json
from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv
from tqdm import tqdm

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI


from agent import agent, extract_text_from_content



EVAL_FILE = "questions.json"
RESULTS_FILE = "rag_llm_judge_results.json"
JUDGE_MODEL = "gpt-4o-mini"
CORRECT_THRESHOLD = 0.7




def load_eval_data(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def call_rag_agent(question: str) -> str:
    """
    Calls your LangChain agent with a single-turn conversation
    and returns the final answer text.
    """

    response = agent.invoke({"messages": [HumanMessage(content=question)]})


    if isinstance(response, dict) and "messages" in response:
        all_messages = response["messages"]
        ai_message = all_messages[-1]
        if hasattr(ai_message, "content"):
            answer = extract_text_from_content(ai_message.content)
        else:
            answer = str(ai_message)
    else:

        answer = str(response)

    if not answer or not answer.strip():
        answer = "[EMPTY_ANSWER]"
    return answer.strip()


def create_judge_llm(api_key: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=JUDGE_MODEL,
        temperature=0.0,
        api_key=api_key,
    )


def judge_answer(
    judge_llm: ChatOpenAI,
    question: str,
    gold_answer: str,
    model_answer: str,
) -> Dict[str, Any]:
    """
    Uses LLM-as-judge to compare model_answer vs gold_answer.

    Returns dict:
      {
        "score": float [0,1],
        "label": "correct" | "partially_correct" | "incorrect",
        "reason": "..."
      }
    """

    system_prompt = (
        "You are a strict evaluator of question-answer pairs in Ukrainian. "
        "You compare the system answer to the gold (reference) answer. "
        "Focus ONLY on factual correctness and completeness, not style. "
        "Return a JSON object with fields: score, label, reason.\n\n"
        "Rules:\n"
        "- score: a number between 0 and 1 (0=totally wrong, 1=fully correct).\n"
        "- label:\n"
        "  - \"correct\" if the answer is essentially fully correct (score >= 0.8),\n"
        "  - \"partially_correct\" if it contains some correct info but is incomplete or partially wrong,\n"
        "  - \"incorrect\" if it is mostly or fully wrong.\n"
        "- reason: short explanation in Ukrainian.\n"
    )

    user_prompt = f"""
Ось запитання, еталонна відповідь і відповідь системи.

Питання:
{question}

Еталонна відповідь:
{gold_answer}

Відповідь системи:
{model_answer}

Проаналізуй, наскільки відповідь системи змістовно збігається з еталонною.
Поверни ТІЛЬКИ JSON у форматі:
{{
  "score": <число від 0 до 1>,
  "label": "correct" | "partially_correct" | "incorrect",
  "reason": "<коротке пояснення українською>"
}}
"""

    resp = judge_llm.invoke(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )

    content = resp.content if hasattr(resp, "content") else str(resp)


    try:
        result = json.loads(content)

        result["score"] = float(result.get("score", 0.0))
        result["label"] = str(result.get("label", "incorrect"))
        result["reason"] = str(result.get("reason", ""))
    except Exception:

        result = {
            "score": 0.0,
            "label": "incorrect",
            "reason": f"Failed to parse JSON from judge. Raw content: {content[:200]}",
        }

    return result



def main():
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    eval_data = load_eval_data(EVAL_FILE)
    judge_llm = create_judge_llm(api_key)

    results = []

    for example in tqdm(eval_data, desc="Evaluating RAG answers with LLM-as-judge"):
        question = example["question"]
        gold_answer = example["answer"]

        model_answer = call_rag_agent(question)

        judge_result = judge_answer(judge_llm, question, gold_answer, model_answer)

        results.append(
            {
                "question": question,
                "gold_answer": gold_answer,
                "model_answer": model_answer,
                "judge_score": judge_result["score"],
                "judge_label": judge_result["label"],
                "judge_reason": judge_result["reason"],
            }
        )


    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    scores = [r["judge_score"] for r in results]
    mean_score = sum(scores) / len(scores) if scores else 0.0

    correct = sum(1 for r in results if r["judge_score"] >= CORRECT_THRESHOLD)
    accuracy = correct / len(results) if results else 0.0

    labels_count = {}
    for r in results:
        labels_count[r["judge_label"]] = labels_count.get(r["judge_label"], 0) + 1

    print("=== LLM-as-judge evaluation of RAG answers ===")
    print(f"Num examples: {len(results)}")
    print(f"Mean score (0–1): {mean_score:.3f}")
    print(f"Accuracy (score >= {CORRECT_THRESHOLD}): {accuracy:.3f}")
    print("Label distribution:", labels_count)
    print(f"Detailed results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
