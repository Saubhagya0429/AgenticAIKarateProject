# 🥋 WKF Karate Rules & Refereeing Agentic AI

An intelligent multi-agent system designed to answer queries regarding **WKF (World Karate Federation)** rules, Kumite scoring, Kata evaluations, and referee guidelines using **Retrieval-Augmented Generation (RAG)** with zero-hallucination guardrails.

---

## 🔗 Live Application
- **Live Streamlit App:** [https://agenticaikarateproject-qeb6l2oskqplrfny49zfuc.streamlit.app/](https://agenticaikarateproject-qeb6l2oskqplrfny49zfuc.streamlit.app/)
- **GitHub Repository:** [https://github.com/Saubhagya0429/AgenticAIKarateProject.git](https://github.com/Saubhagya0429/AgenticAIKarateProject.git)

---

## 🔄 Sequence & Message Flow
1. **User Request:** User submits a query via the Streamlit UI (or clicks a quick-start sample question).
2. **Intent Classification:** Router Agent checks if the query belongs to the WKF Karate domain.
3. **Routing:** Out-of-scope queries get a polite guardrail refusal. In-scope queries are routed to the RAG Specialist Agent.
4. **Context Retrieval:** RAG Specialist searches the local FAISS Vectorstore (`k=12`) for relevant WKF rulebook chunks and tracks PDF page numbers.
5. **Synthesis & Self-Critique:** LLM generates a strictly grounded answer, and the Reflection Agent verifies it contains no outside hallucinations before displaying it with expandable source citations.

---

## 🧠 Agentic Design Patterns Implemented
1. **Router Pattern:** Directs input based on intent to prevent unnecessary vector search and block off-topic queries.
2. **Domain RAG Pattern:** Queries the local FAISS knowledge base and synthesizes answers strictly from retrieved rulebook excerpts.
3. **Reflection / Guardrail Pattern:** Audits draft answers for clarity and strictly blocks unsupported facts or outside knowledge.

---

## ⚙️ Model Selection Strategy

| Sub-task | Model (Provider) | Why Chosen |
| :--- | :--- | :--- |
| **Intent Routing** | `openai/gpt-oss-20b` (Groq) | Low latency and free-tier friendly for fast intent classification. |
| **Deep Reasoning & RAG** | `openai/gpt-oss-120b` (Groq) | High reasoning quality for accurate, grounded rule interpretations. |
| **Reflection & QC** | `openai/gpt-oss-20b` (Groq) | Fast self-critique pass ensuring tone, formatting, and zero hallucination. |

*(Migrated from deprecated `llama-3.1-8b-instant` and `llama-3.3-70b-versatile` models in December 2026.)*

---

## 📚 RAG Pipeline & Knowledge Base
- **Corpus:** 657 pages of official WKF PDFs (including *WKF Kumite Competition Rules 2026*, *Kata*, *Para Karate*, *Referee Rules*, and tournament regulations).
- **Chunking:** `RecursiveCharacterTextSplitter` (1,336 total chunks).
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (local HuggingFace).
- **Vector Store:** Local **FAISS** (`vectorstore/db_faiss`).
- **UI Features:** Interactive sidebar with stack overview, one-click quick-start questions, and expandable **PDF & page number citations**.

---

## ✅ Sample Retrieval Evaluation

| # | Sample Query | Relevance | Evaluation |
| :- | :--- | :--- | :--- |
| 1 | "What is an Ippon in Kumite and how many points is it?" | High | **Pass:** Cited 3 points from *WKF Kumite 2026* rules. |
| 2 | "How are victory points calculated for Round-robin in Kumite?" | High | **Pass:** Cited 3 / 1 / 0 points and Hantei rule (Section 2.3). |
| 3 | "What triggers a Hansoku penalty?" | High | **Pass:** Listed serious violations and disqualifications. |
| 4 | "Explain Kata evaluation criteria." | High | **Pass:** Detailed official Kata evaluation guidelines. |
| 5 | "How do I bake a chocolate cake?" | N/A | **Pass:** Blocked correctly by Router Agent guardrail. |

---

## 🚀 Local Setup

1. **Clone repository:**
   ```bash
   git clone [https://github.com/Saubhagya0429/AgenticAIKarateProject.git](https://github.com/Saubhagya0429/AgenticAIKarateProject.git)
   cd AgenticAIKarateProject
   ```

2. **Activate Virtual Environment (Windows PowerShell):**
   ```powershell
   .\venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables:**
   Create a `.env` file in the root directory and add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

5. **Run the application:**
   ```bash
   streamlit run gui.py
   ```

⚠️ Known Limitations
- Knowledge base relies on static WKF PDF documentation (requires re-running python ingest.py when adding new rulebooks).
- Video/Image analysis of Karate techniques is not currently supported.

🔄 Recent Updates (Dec 2026)
- Migrated multi-agent pipeline to openai/gpt-oss-20b and openai/gpt-oss-120b on Groq after upstream model deprecation.
- Added WKF Kumite Competition Rules 2026 to the FAISS vector database (657 pages, 1,336 chunks).
- Strengthened Strict Grounding & Reflection Guardrails to eliminate hallucinations.
- Enhanced Streamlit UI with a portfolio sidebar, quick-start buttons, and expandable source citations.