import os
import sys
from dotenv import load_dotenv
from groq import Groq
import chromadb
from chromadb.utils import embedding_functions

load_dotenv()

print("Setting up RAGAS evaluation...")

# ── CONNECT TO CHROMADB ────────────────────────────────────
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

chroma_client = chromadb.PersistentClient(path="./chroma_db")

try:
    collection = chroma_client.get_collection(
        name="documents",
        embedding_function=embedding_fn
    )
    print(f"Connected to ChromaDB — {collection.count()} chunks available")
except Exception as e:
    print(f"ERROR: Could not connect to ChromaDB: {e}")
    print("Make sure you ran Day 6 and uploaded at least one PDF first.")
    sys.exit(1)

# ── GROQ CLIENT ────────────────────────────────────────────
api_key = os.getenv("GROQ_API_KEY")
groq_client = Groq(api_key=api_key)


# ── RAG FUNCTION ───────────────────────────────────────────
def rag_answer(question: str, n_results: int = 3) -> tuple[str, list[str]]:
    results = collection.query(
        query_texts=[question],
        n_results=min(n_results, collection.count())
    )
    retrieved_chunks = results["documents"][0]

    context = "\n\n---\n\n".join(retrieved_chunks)
    prompt = f"""Answer based ONLY on the context below.
If not in context, say 'I cannot find this information.'

Context:
{context}

Question: {question}

Answer:"""

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": "Answer only from provided context."},
            {"role": "user", "content": prompt}
        ]
    )
    answer = response.choices[0].message.content
    return answer, retrieved_chunks


# ── TEST QUESTIONS ─────────────────────────────────────────
test_questions = [
    "What is the Sleep Disorder Detection project about?",
    "What tools were used in the Sleep Disorder Detection project?",
    "What was the goal of the Cyclistic Bike Share Analysis?",
    "How many bike ride records were analyzed in the Cyclistic project?",
    "What tools were used in the Cyclistic Bike Share Analysis?"
]

ground_truths = [
    "The Sleep Disorder Detection project involved building a machine learning model that predicts sleep disorder categories using sleep pattern datasets such as heart rate, stress levels, sleep duration, and quality.",
    "The tools used in the Sleep Disorder Detection project were Python, Pandas, NumPy, Scikit-Learn, and Matplotlib.",
    "The goal of the Cyclistic Bike Share Analysis was to find insights to convert casual users into paid annual members by identifying differences between casual riders and annual members.",
    "The Cyclistic Bike Share Analysis explored over 1 million bike ride records.",
    "The tools used in the Cyclistic Bike Share Analysis were Python, Pandas, Matplotlib, Data Visualization, and Data Storytelling."
]


# ── RUN RAG ON ALL QUESTIONS ───────────────────────────────
print(f"\nRunning RAG on {len(test_questions)} test questions...")

questions_list = []
answers_list = []
contexts_list = []
ground_truths_list = []

for i, question in enumerate(test_questions):
    print(f"  Question {i+1}/{len(test_questions)}: {question[:50]}...")
    answer, chunks = rag_answer(question)
    questions_list.append(question)
    answers_list.append(answer)
    contexts_list.append(chunks)
    ground_truths_list.append(ground_truths[i])

print(f"\nRAG complete — now running RAGAS evaluation...")


# ── RAGAS EVALUATION ───────────────────────────────────────
# This section works for RAGAS 0.2.x and above
try:
    from datasets import Dataset
    from ragas import evaluate
    from langchain_groq import ChatGroq
    from langchain_huggingface import HuggingFaceEmbeddings

    # Build dataset
    ragas_data = {
        "question": questions_list,
        "answer": answers_list,
        "contexts": contexts_list,
        "ground_truth": ground_truths_list
    }
    dataset = Dataset.from_dict(ragas_data)
    print(f"Dataset built — {len(dataset)} samples")

    # Try newer RAGAS API first (0.2.x+)
    try:
        from ragas.metrics.collections import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        )
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper

        langchain_llm = ChatGroq(
            api_key=api_key,
            model_name="llama-3.1-8b-instant",
            temperature=0
        )
        langchain_embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )
        ragas_llm = LangchainLLMWrapper(langchain_llm)
        ragas_embeddings = LangchainEmbeddingsWrapper(langchain_embeddings)

        print("\nRunning RAGAS evaluation (1-2 minutes)...\n")
        results = evaluate(
            dataset=dataset,
            metrics=[
                faithfulness(),
                answer_relevancy(),
                context_precision(),
                context_recall()
            ],
            llm=ragas_llm,
            embeddings=ragas_embeddings
        )

    except (ImportError, TypeError):
        # Fall back to older RAGAS API (0.1.x)
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        )
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper

        langchain_llm = ChatGroq(
            api_key=api_key,
            model_name="llama-3.1-8b-instant",
            temperature=0
        )
        langchain_embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )

        print("\nRunning RAGAS evaluation (1-2 minutes)...\n")
        results = evaluate(
            dataset=dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall
            ],
            llm=LangchainLLMWrapper(langchain_llm),
            embeddings=LangchainEmbeddingsWrapper(langchain_embeddings)
        )

    # ── PRINT RESULTS ──────────────────────────────────────
    print("\n" + "="*60)
    print("RAGAS EVALUATION RESULTS")
    print("="*60)

    df = results.to_pandas()

    print(f"\nOverall Scores:")
    print(f"  Faithfulness:      {df['faithfulness'].mean():.3f}  (is answer grounded in context?)")
    print(f"  Answer Relevancy:  {df['answer_relevancy'].mean():.3f}  (does answer address question?)")
    print(f"  Context Precision: {df['context_precision'].mean():.3f}  (are retrieved chunks relevant?)")
    print(f"  Context Recall:    {df['context_recall'].mean():.3f}  (did we retrieve enough info?)")

    print(f"\nPer-question breakdown:")
    for i, row in df.iterrows():
        print(f"\n  Q{i+1}: {test_questions[i][:60]}")
        print(f"    Faithfulness:      {row['faithfulness']:.3f}")
        print(f"    Answer Relevancy:  {row['answer_relevancy']:.3f}")
        print(f"    Context Precision: {row['context_precision']:.3f}")
        print(f"    Context Recall:    {row['context_recall']:.3f}")

    print("\n" + "="*60)
    print("Interpretation guide:")
    print("  0.8 - 1.0 = Excellent")
    print("  0.6 - 0.8 = Good")
    print("  0.4 - 0.6 = Needs improvement")
    print("  0.0 - 0.4 = Poor")
    print("="*60)

    df.to_csv("ragas_results.csv", index=False)
    print(f"\nResults saved to ragas_results.csv")

except Exception as e:
    print(f"\nRAGAS evaluation error: {str(e)}")
    print("\nFalling back to manual evaluation...\n")

    # ── MANUAL EVALUATION (no RAGAS dependency) ────────────
    # Simple scoring without RAGAS — always works
    print("="*60)
    print("MANUAL EVALUATION RESULTS")
    print("="*60)

    for i, (q, a, chunks, gt) in enumerate(zip(
        questions_list, answers_list, contexts_list, ground_truths_list
    )):
        # Simple faithfulness check — are key words from answer in chunks?
        context_combined = " ".join(chunks).lower()
        answer_words = set(a.lower().split())
        context_words = set(context_combined.split())
        overlap = len(answer_words & context_words) / max(len(answer_words), 1)

        # Simple relevancy — does answer contain question keywords?
        q_words = set(q.lower().split()) - {"what","is","the","are","how","many","were","used","in"}
        a_words = set(a.lower().split())
        relevancy = len(q_words & a_words) / max(len(q_words), 1)

        print(f"\nQ{i+1}: {q[:60]}")
        print(f"  Answer: {a[:100]}...")
        print(f"  Word overlap with context: {overlap:.2f}")
        print(f"  Keyword relevancy:         {relevancy:.2f}")
        print(f"  Ground truth: {gt[:80]}...")

    print("\n" + "="*60)
    print("Note: Install RAGAS properly for full LLM-based evaluation")
    print("Run: pip show ragas  — and share the version number")
    print("="*60)