import pytest
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.run_config import RunConfig

from ragas.metrics import Faithfulness, AnswerRelevancy

# FIX 2: Import FastAPI TestClient and your app
from fastapi.testclient import TestClient
from evaluation.evidence import load_questions
from main import app 
from models import make_judge_llm

def test_rag_regression_gate():
    print("\n[CI/CD] Starting RAG Regression Gate...")

    # FIX 3: Spin up the app context to initialize the ML components!
    with TestClient(app):
        # Now we can safely grab the initialized tools from app.state
        query_rewriter = app.state.query_rewriter
        retriever = app.state.retriever
        qa_chain = app.state.qa_chain
        embedding_function = app.state.embedding_function
        
        # ==========================================
        # 1. THE GOLDEN DATASET (20 Targeted Questions)
        # ==========================================
        # The full 40-question benchmark lives in the same file; CI uses 20 to stay fast.
        gate_rows = load_questions(ci_gate_only=True)
        golden_questions = [row["question"] for row in gate_rows]
        golden_truths = [row["reference"] for row in gate_rows]

        answers = []
        contexts = []

        # ==========================================
        # 2. GENERATE ANSWERS
        # ==========================================
        print("[CI/CD] Generating answers via Split-Brain pipeline...")
        for q in golden_questions:
            optimized_query = query_rewriter.invoke({"input": q, "chat_history": "No prior conversation."})
            retrieved_docs = retriever.invoke(optimized_query)
            response_text = qa_chain.invoke({"input": q, "context": retrieved_docs})
            
            answers.append(response_text)
            contexts.append([doc.page_content for doc in retrieved_docs])

        data = {
            "question": golden_questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": golden_truths
        }
        dataset = Dataset.from_dict(data)

        # ==========================================
        # 3. RUN RAGAS EVALUATION
        # ==========================================
        print("[CI/CD] Grading answers using LLM-as-a-Judge...")
        result = evaluate(
            dataset=dataset,
            metrics=[Faithfulness(), AnswerRelevancy(strictness=1)],
            llm=make_judge_llm(),
            embeddings=embedding_function, 
            raise_exceptions=False,
            run_config=RunConfig(max_workers=1, max_retries=3) 
        )
        
        df = result.to_pandas()
        
        # Calculate dataset averages (ignoring NaNs from failed LLM calls)
        avg_faithfulness = df['faithfulness'].mean()
        avg_relevancy = df['answer_relevancy'].mean()
        
        print(f"\n--- CI/CD PIPELINE RESULTS ---")
        print(f"Average Faithfulness: {avg_faithfulness:.4f}")
        print(f"Average Answer Relevancy: {avg_relevancy:.4f}")

        # ==========================================
        # 4. THE REGRESSION GATE (The Magic Step)
        # ==========================================
        THRESHOLD = 0.85
        
        # If the score is below 0.85, this assert will trigger a fatal error and block the pipeline!
        assert avg_faithfulness >= THRESHOLD, f"🚨 REGRESSION DETECTED! Faithfulness dropped to {avg_faithfulness:.4f}"
        assert avg_relevancy >= THRESHOLD, f"🚨 REGRESSION DETECTED! Relevancy dropped to {avg_relevancy:.4f}"
        
        print("✅ System passed regression testing. Code is safe to merge into production.")