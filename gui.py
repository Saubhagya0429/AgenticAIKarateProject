import warnings
warnings.filterwarnings("ignore")

import os
import json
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

# =========================================================
# 2. VECTOR STORE LOADING (RAG Component)
# =========================================================
@st.cache_resource
def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # ඔයාගේ Folder Path එක: vectorstore/db_faiss
    db_path = os.path.join("vectorstore", "db_faiss")
    
    if os.path.exists(db_path):
        return FAISS.load_local(db_path, embeddings, allow_dangerous_deserialization=True)
    else:
        st.error(f"FAISS Vectorstore directory '{db_path}' not found!")
        return None

vectorstore = load_vectorstore()
# =========================================================
# 3. DUAL MODEL SELECTION (Assignment Requirement 4c)
# =========================================================
# Fast Model - Low Latency Intent Routing & Classification
router_llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.0
)

# High Reasoning Model - Deep Reasoning & RAG Synthesis
rag_llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.2
)

# =========================================================
# 4. AGENTIC AI DESIGN PATTERNS
# =========================================================

# --- AGENT 1: ROUTER AGENT (Intent Pattern) ---
def router_agent(user_query: str) -> dict:
    """Classifies whether the query is related to WKF Karate rules or not."""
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

# --- AGENT 2: RAG SPECIALIST AGENT (Domain Pattern) ---
def rag_agent(user_query: str, db) -> str:
    """Retrieves relevant chunks from FAISS DB and generates RAG response."""
    docs = db.similarity_search(user_query, k=4)
    context_text = "\n\n".join([doc.page_content for doc in docs])
    
    prompt = ChatPromptTemplate.from_template(
        """You are an expert WKF (World Karate Federation) Rules Specialist Agent.
Answer the user's question accurately based strictly on the provided WKF Rulebook context.

Context from Official WKF Rulebook:
{context}

User Question: {query}
Answer clearly, citing relevant WKF rules or penalty points where applicable:"""
    )
    chain = prompt | rag_llm
    return chain.invoke({"context": context_text, "query": user_query}).content

# --- AGENT 3: REFLECTION AGENT (Self-Critique Pattern) ---
def reflection_agent(draft_answer: str, user_query: str) -> str:
    """Performs Quality Control and polishes the draft output."""
    prompt = ChatPromptTemplate.from_template(
        """You are a Quality Control Agent for the Karate AI System.
Review this draft response for clarity, tone, and professional formatting.

User Question: {query}
Draft Answer: {draft}

If accurate and well-structured, return it as is. Otherwise, make minor polishes. Output ONLY the final response:"""
    )
    chain = prompt | router_llm
    return chain.invoke({"query": user_query, "draft": draft_answer}).content

# =========================================================
# 4. ORCHESTRATOR PIPELINE WITH UI STATUS
# =========================================================
def run_agentic_pipeline(user_query: str, db, status_container):
    # Step 1: Router Agent Process
    status_container.write("1. 🧠 **Router Agent:** Analyzing user prompt intent using Llama-3.1-8b...")
    route_info = router_agent(user_query)
    
    is_karate = route_info.get("is_karate_query", False)
    category = route_info.get("category", "kumite")
    
    # Non-Karate Question Handling
    if not is_karate:
        status_container.write("2. 🛑 **Router Agent:** Detected Out-of-Scope query.")
        status_container.write("3. 🛡️ **Router Agent:** Triggered Guardrail response directly.")
        return "I am specialized in WKF Karate Rules and Regulations. Please ask a question related to Kumite, Kata, or refereeing rules!"
    
    # Greetings Handling
    if category == "greeting":
        status_container.write("2. 👋 **Router Agent:** Greeting detected.")
        return "OSS! Hello! I am your WKF Karate Rules AI Assistant. How can I help you with Karate rules or scoring today?"
        
    # Step 2: RAG Specialist Agent Process
    status_container.write(f"2. 🔄 **Router Agent -> RAG Agent:** Transferring control to RAG Specialist Agent ({category.upper()} mode).")
    status_container.write("3. 📚 **RAG Specialist Agent:** Querying FAISS Vector Database & synthesizing with Llama-3.3-70b...")
    draft = rag_agent(user_query, db)
    
    # Step 3: Reflection Agent Process
    status_container.write("4. 🔍 **RAG Agent -> Reflection Agent:** Passing draft answer for Quality Control & Self-Critique...")
    final_output = reflection_agent(draft, user_query)
    
    status_container.write("5. ✅ **Reflection Agent:** Quality check passed! Delivering final response.")
    return final_output

# =========================================================
# 5. STREAMLIT USER INTERFACE
# =========================================================
st.title("🥋 WKF Karate Rules & Refereeing Agentic AI")
st.caption("Grounded Knowledge Base | Multi-Agent Architecture | Groq LLMs")

# Chat History Session State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "OSS! I am your WKF Karate Rules Assistant. Ask me anything about Kumite, Kata, or Referee guidelines."}
    ]

# Display Previous Messages
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# User Chat Input
if user_input := st.chat_input("Ask about WKF Karate Rules..."):
    # Add User Message to UI
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.chat_message("user").write(user_input)

    # Process through Agentic Pipeline
    if vectorstore is not None:
        with st.chat_message("assistant"):
            # UI Expander for Agent-to-Agent Communication Status
            with st.status("🤖 Agent-to-Agent Communication Active...", expanded=True) as status_box:
                response = run_agentic_pipeline(user_input, vectorstore, status_box)
                status_box.update(label="⚡ Multi-Agent Pipeline Completed!", state="complete", expanded=False)
            
            # Display Final Assistant Response
            st.write(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
    else:
        st.error("Vectorstore not loaded properly. Please check your database directory.")