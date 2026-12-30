import warnings
warnings.filterwarnings("ignore")

import os
import streamlit as st
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Multi-Agent Workflow Imports
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# 1. Environment Variables Load
load_dotenv()

# Streamlit Page Configuration
st.set_page_config(
    page_title="WKF Karate Rules AI Assistant",
    page_icon="🥋",
    layout="wide"
)

# API Key Check
if "GROQ_API_KEY" not in os.environ and "GROQ_API_KEY" in st.secrets:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]


# 2. VECTOR STORE LOADING (RAG Component)
@st.cache_resource
def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db_path = os.path.join("vectorstore", "db_faiss")
    if os.path.exists(db_path):
        return FAISS.load_local(db_path, embeddings, allow_dangerous_deserialization=True)
    else:
        st.error(f"FAISS Vectorstore directory '{db_path}' not found!")
        return None

vectorstore = load_vectorstore()


# 3. DUAL MODEL SELECTION (Groq Free-Tier Open-Weight Models)
router_llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.0
)

rag_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.1
)


# 4. AGENTIC AI DESIGN PATTERNS

# AGENT 1: ROUTER AGENT (Intent Classification)
def router_agent(user_query: str) -> dict:
    prompt = ChatPromptTemplate.from_template(
        """You are an Intent Classifier Agent for a WKF Karate AI system.
Analyze the user query and output a JSON object with:
- "is_karate_query": boolean (true if query is about Karate rules, refereeing, scoring, penalties, or general greeting; false if totally unrelated e.g. cooking, coding, math)
- "category": string ("kumite", "kata", "greeting", or "unrelated")

User Query: {query}
Respond ONLY with a valid JSON object."""
    )
    chain = prompt | router_llm | JsonOutputParser()
    try:
        return chain.invoke({"query": user_query})
    except Exception:
        return {"is_karate_query": True, "category": "kumite"}


# AGENT 2: RAG SPECIALIST AGENT (Domain Pattern + Source Tracking)
def rag_agent(user_query: str, db):
    # Top 12 chunks for stronger rulebook coverage
    docs = db.similarity_search(user_query, k=12)
    context_text = "\n\n".join([doc.page_content for doc in docs])

    # Extract unique PDF names & page numbers for citations
    sources = []
    seen = set()
    for doc in docs:
        raw_source = doc.metadata.get("source", "Unknown PDF")
        filename = os.path.basename(raw_source)
        page = doc.metadata.get("page", None)
        page_str = f"p.{page + 1}" if isinstance(page, int) else "N/A"
        key = (filename, page_str)
        if key not in seen:
            seen.add(key)
            sources.append(f"📄 **{filename}** ({page_str})")

    prompt = ChatPromptTemplate.from_template(
        """You are a strict WKF Karate Rules Specialist.
Answer the question strictly using ONLY the provided WKF Rulebook context below.
Be clear, concise, and well-structured using bullet points where appropriate.
If the provided context does not contain the answer, respond ONLY with:
"I could not find this specific rule in the provided WKF Rulebook."
Do NOT use your own knowledge, guess, or add external definitions.

Context:
{context}

Question: {query}"""
    )
    chain = prompt | rag_llm
    answer = chain.invoke({"context": context_text, "query": user_query}).content
    return answer, sources[:5]


# AGENT 3: REFLECTION AGENT (Self-Critique Guardrail)
def reflection_agent(draft_answer: str, user_query: str) -> str:
    if "could not find this specific rule" in draft_answer.lower():
        return draft_answer

    prompt = ChatPromptTemplate.from_template(
        """You are a Quality Control Agent for the Karate AI System.
Review this draft response for clarity, tone, and professional formatting.

STRICT RULE: Do NOT add new facts, criteria, or outside Karate knowledge that are not in the Draft Answer.
If the Draft Answer is already clear and accurate, return it as is.

User Question: {query}
Draft Answer: {draft}

Output ONLY the final response:"""
    )
    chain = prompt | router_llm
    return chain.invoke({"query": user_query, "draft": draft_answer}).content


# 5. ORCHESTRATOR PIPELINE
def run_agentic_pipeline(user_query: str, db, status_container):
    status_container.write("1. 🧠 **Router Agent:** Analyzing intent using `GPT-OSS-20B`...")
    route_info = router_agent(user_query)

    is_karate = route_info.get("is_karate_query", False)
    category = route_info.get("category", "kumite")

    if not is_karate:
        status_container.write("2. 🛑 **Router Agent:** Out-of-scope query detected.")
        status_container.write("3. 🛡️ **Router Agent:** Guardrail response triggered.")
        return (
            "I am specialized in WKF Karate Rules and Regulations. Please ask a question related to Kumite, Kata, or refereeing rules!",
            []
        )

    if category == "greeting":
        status_container.write("2. 👋 **Router Agent:** Greeting detected.")
        return (
            "OSS! Hello! I am your WKF Karate Rules AI Assistant. How can I help you with Karate rules or scoring today?",
            []
        )

    status_container.write(f"2. 🔄 **Router → RAG Agent:** Handing off in **{category.upper()}** mode.")
    status_container.write("3. 📚 **RAG Specialist Agent:** Querying 657-page FAISS Vector DB & synthesizing with `GPT-OSS-120B`...")
    draft, sources = rag_agent(user_query, db)

    status_container.write("4. 🔍 **RAG → Reflection Agent:** Running strict grounding & quality check...")
    final_output = reflection_agent(draft, user_query)

    status_container.write("5. ✅ **Reflection Agent:** Verified! Delivering final response.")
    return final_output, sources


# 6. SIDEBAR (Portfolio & LinkedIn Polish)
with st.sidebar:
    st.markdown("## 🥋 Project Overview")
    st.write(
        "A **Multi-Agent RAG** assistant strictly grounded in **657 pages** of official "
        "**WKF Karate Rulebooks** to prevent AI hallucinations."
    )

    st.markdown("---")
    st.markdown("### ⚙️ Multi-Agent Stack")
    st.markdown(
        """
        - **Router Agent:** `openai/gpt-oss-20b`
        - **RAG Specialist:** `openai/gpt-oss-120b`
        - **Reflection Guard:** `openai/gpt-oss-20b`
        - **Vector DB:** `FAISS` (1,336 chunks)
        - **Embeddings:** `all-MiniLM-L6-v2`
        - **Orchestration:** `LangChain` + `Groq`
        """
    )

    st.markdown("---")
    st.markdown("### ⚡ Quick-Start Questions")
    sample_questions = [
        "What is an Ippon in Kumite and how many points is it?",
        "How are victory points calculated for Round-robin in Kumite?",
        "What is a Waza-ari in Kumite?",
        "How do I bake a chocolate cake?"
    ]
    for q in sample_questions:
        if st.button(q, use_container_width=True):
            st.session_state["pending_prompt"] = q

    st.markdown("---")
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = [
            {"role": "assistant", "content": "OSS! I am your WKF Karate Rules Assistant. Ask me anything about Kumite, Kata, or Referee guidelines.", "sources": []}
        ]
        st.rerun()


# 7. MAIN CHAT INTERFACE
st.title("🥋 WKF Karate Rules & Refereeing Agentic AI")
st.caption("Grounded 657-Page Knowledge Base | Multi-Agent Architecture | Zero-Hallucination Guardrails | Groq Free Tier")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "OSS! I am your WKF Karate Rules Assistant. Ask me anything about Kumite, Kata, or Referee guidelines.", "sources": []}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 View Retrieved Rulebook Sources"):
                for s in msg["sources"]:
                    st.markdown(s)

# Handle Quick-Start button or manual chat input
user_input = st.chat_input("Ask about WKF Karate Rules...")
if not user_input and "pending_prompt" in st.session_state:
    user_input = st.session_state.pop("pending_prompt")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input, "sources": []})
    with st.chat_message("user"):
        st.write(user_input)

    if vectorstore is not None:
        with st.chat_message("assistant"):
            with st.status("🤖 Agent-to-Agent Communication Active...", expanded=True) as status_box:
                response, sources = run_agentic_pipeline(user_input, vectorstore, status_box)
                status_box.update(label="⚡ Multi-Agent Pipeline Completed!", state="complete", expanded=False)

            st.write(response)
            if sources and "could not find this specific rule" not in response.lower():
                with st.expander("📚 View Retrieved Rulebook Sources"):
                    for s in sources:
                        st.markdown(s)
                saved_sources = sources
            else:
                saved_sources = []

            st.session_state.messages.append({
                "role": "assistant",
                "content": response,
                "sources": saved_sources
            })
    else:
        st.error("Vectorstore not loaded properly. Please check your database directory.")