import os
from typing import TypedDict

from dotenv import load_dotenv
import chromadb

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from langgraph.graph import StateGraph, END


# =========================
# LOAD ENVIRONMENT
# =========================

load_dotenv()


# =========================
# STATE DEFINITION
# =========================

class AgentState(TypedDict):
    question: str
    rewritten_question: str
    documents: list[str]
    answer: str
    grade: str
    retry_count: int


# =========================
# LLM SETUP
# =========================

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)


# =========================
# CHROMADB SETUP
# =========================

chroma_client = chromadb.PersistentClient(path="./chroma_db")

collection = chroma_client.get_or_create_collection(
    name="knowledge_base",
    metadata={"hnsw:space": "cosine"}
)


# =========================
# CONFIG
# =========================

MAX_RETRIES = 2


# =========================
# QUESTION REWRITER
# =========================

def rewrite_question(state: AgentState) -> AgentState:

    question = state["question"]

    print(f"\n[REWRITE] Rewriting question...")

    rewrite_prompt = f"""
Rewrite the following question to improve vector database retrieval.

Keep the meaning the same while making the wording clearer and more specific.

Question:
{question}
"""

    try:
        response = llm.invoke(rewrite_prompt)
        rewritten_question = response.content.strip()

        print(f"[REWRITE] Rewritten Question: {rewritten_question}")

    except Exception as error:
        print(f"[REWRITE] Failed: {error}")
        rewritten_question = question

    return {
        **state,
        "rewritten_question": rewritten_question,
        "retry_count": state.get("retry_count", 0) + 1
    }


# =========================
# RETRIEVAL
# =========================

def retrieve(state: AgentState) -> AgentState:

    question = state.get("rewritten_question") or state["question"]

    print(f"\n[RETRIEVE] Searching for: {question}")

    try:
        results = collection.query(
            query_texts=[question],
            n_results=5
        )

        retrieved_docs = results["documents"][0]

        print(f"[RETRIEVE] Retrieved {len(retrieved_docs)} documents.")

    except Exception as error:
        print(f"[RETRIEVE] ChromaDB query failed: {error}")
        retrieved_docs = []

    return {
        **state,
        "documents": retrieved_docs
    }


# =========================
# ANSWER GENERATION
# =========================

def generate_answer(state: AgentState) -> AgentState:

    question = state.get("rewritten_question") or state["question"]

    documents = state.get("documents", [])

    print(f"\n[GENERATE] Generating answer...")

    if not documents:

        return {
            **state,
            "answer": "Sorry, I could not find relevant information for this question."
        }

    context = "\n\n".join(
        [f"Document {i+1}:\n{doc}" for i, doc in enumerate(documents)]
    )

    system_prompt = """
You are a helpful assistant.

Answer ONLY using the provided documents.

If the documents do not contain enough information,
say you do not know.

Do not hallucinate or use outside knowledge.
"""

    user_prompt = f"""
Documents:
{context}

Question:
{question}

Answer using only the documents above.
"""

    try:

        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ])

        answer = response.content.strip()

        print(f"[GENERATE] Answer generated.")

    except Exception as error:

        print(f"[GENERATE] Failed: {error}")

        answer = "Sorry, I could not generate an answer."

    return {
        **state,
        "answer": answer
    }


# =========================
# ANSWER GRADING
# =========================

def grade_answer(state: AgentState) -> AgentState:

    question = state["question"]

    documents = state.get("documents", [])

    answer = state.get("answer", "")

    print(f"\n[GRADE] Evaluating answer quality...")

    context = "\n\n".join(documents)

    grading_prompt = f"""
You are a strict grader.

Determine whether the answer is fully supported
by the provided documents.

Documents:
{context}

Question:
{question}

Answer:
{answer}

Instructions:
- Use ONLY the documents.
- If the answer is correct and grounded, respond PASS
- If the answer is unsupported, incomplete, or incorrect, respond FAIL

Respond with ONLY:
PASS
or
FAIL
"""

    try:

        response = llm.invoke(grading_prompt)

        result = response.content.strip().upper()

        print(f"[GRADE RESULT] {result}")

        grade = "pass" if "PASS" in result else "fail"

    except Exception as error:

        print(f"[GRADE] Failed: {error}")

        grade = "fail"

    return {
        **state,
        "grade": grade
    }


# =========================
# HALLUCINATION CHECK
# =========================

def detect_hallucination(state: AgentState) -> AgentState:

    documents = state.get("documents", [])

    answer = state.get("answer", "")

    print(f"\n[HALLUCINATION CHECK] Checking grounding...")

    context = "\n\n".join(documents)

    hallucination_prompt = f"""
You are detecting hallucinations.

Determine whether the answer is grounded
in the provided documents.

Documents:
{context}

Answer:
{answer}

Respond with ONLY:
GROUNDED
or
HALLUCINATED
"""

    try:

        response = llm.invoke(hallucination_prompt)

        result = response.content.strip().upper()

        print(f"[HALLUCINATION RESULT] {result}")

        if "HALLUCINATED" in result:
            grade = "fail"
        else:
            grade = state.get("grade", "fail")

    except Exception as error:

        print(f"[HALLUCINATION CHECK FAILED] {error}")

        grade = "fail"

    return {
        **state,
        "grade": grade
    }


# =========================
# ROUTER LOGIC
# =========================

def decide_next_step(state: AgentState):

    grade = state.get("grade", "fail")

    retries = state.get("retry_count", 0)

    print(f"\n[ROUTER] Grade: {grade}")
    print(f"[ROUTER] Retry Count: {retries}")

    if grade == "pass":
        print("[ROUTER] Answer accepted.")
        return "end"

    if retries >= MAX_RETRIES:
        print("[ROUTER] Max retries reached.")
        return "end"

    print("[ROUTER] Retrying with rewritten query.")

    return "rewrite"


# =========================
# BUILD LANGGRAPH
# =========================

workflow = StateGraph(AgentState)

workflow.add_node("rewrite", rewrite_question)

workflow.add_node("retrieve", retrieve)

workflow.add_node("generate", generate_answer)

workflow.add_node("grade", grade_answer)

workflow.add_node("hallucination", detect_hallucination)


workflow.set_entry_point("rewrite")

workflow.add_edge("rewrite", "retrieve")

workflow.add_edge("retrieve", "generate")

workflow.add_edge("generate", "grade")

workflow.add_edge("grade", "hallucination")


workflow.add_conditional_edges(
    "hallucination",
    decide_next_step,
    {
        "rewrite": "rewrite",
        "end": END
    }
)


app = workflow.compile()


# =========================
# MAIN LOOP
# =========================

if __name__ == "__main__":

    print("\nSelf-Healing RAG Agent Started")

    while True:

        question = input("\nAsk a question (or type 'quit'): ")

        if question.lower() == "quit":
            break

        initial_state = {
            "question": question,
            "rewritten_question": "",
            "documents": [],
            "answer": "",
            "grade": "",
            "retry_count": 0
        }

        result = app.invoke(initial_state)

        print("\n==============================")
        print("FINAL ANSWER")
        print("==============================\n")

        print(result["answer"])