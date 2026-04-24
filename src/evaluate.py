from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from src.config import llm, embeddings
from src.rag import run_rag

EVAL_QUESTIONS = [
    {
        "question": "What is the primary difference between RAG and standard LLMs regarding knowledge access?",
        "ground_truth": "Standard LLMs have a training cutoff and cannot access info after that date, while RAG uses external knowledge bases to provide up-to-date information."
    },
    {
        "question": "How do vector databases perform a search compared to traditional SQL databases?",
        "ground_truth": "SQL databases rely on keyword matching and row/column structures, whereas vector databases use embeddings and semantic search to find meaning."
    },
    {
        "question": "What defines an Agentic AI workflow compared to a linear RAG pipeline?",
        "ground_truth": "Linear RAG is a simple Retrieve-and-Generate process, whereas Agentic workflows involve iterative reasoning and the ability to choose and use different tools."
    },
    {
        "question": "Name two metrics used by Ragas and what they measure.",
        "ground_truth": "Faithfulness measures if the answer is grounded in the context, and Answer Relevancy measures how well the answer addresses the user's specific query."
    }
]

def run_evaluation(vectorstore):
    q, a, c, g = [], [], [], []
    for item in EVAL_QUESTIONS:
        ans, ctx = run_rag(item["question"], vectorstore)
        q.append(item["question"])
        a.append(ans)
        c.append([str(x) for x in ctx])
        g.append(item["ground_truth"])

    dataset = Dataset.from_dict({"question": q, "answer": a, "contexts": c, "ground_truth": g})
    
    ragas_llm = LangchainLLMWrapper(llm)
    ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)
    
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    for m in metrics:
        m.llm = ragas_llm
        if hasattr(m, "embeddings"): m.embeddings = ragas_embeddings

    return evaluate(dataset=dataset, metrics=metrics)

def print_report(result):
    print("\n========== RAGAS REPORT ==========")
    print(result.to_pandas().mean(numeric_only=True))