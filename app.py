import warnings
warnings.filterwarnings("ignore")

import os
from dotenv import load_dotenv
from groq import Groq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load environment variables
load_dotenv()

DB_FAISS_PATH = "vectorstore/db_faiss"

# Initialize Groq Client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def load_vector_db():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    db = FAISS.load_local(
        DB_FAISS_PATH, 
        embeddings, 
        allow_dangerous_deserialization=True
    )
    return db

def generate_rag_response(query_text):
    db = load_vector_db()
    
    # Retrieve top 3 relevant text chunks
    docs = db.similarity_search(query_text, k=3)
    
    # Combine retrieved context
    context = "\n\n".join([doc.page_content for doc in docs])
    
    # Build System Prompt
    prompt = f"""
You are an intelligent AI assistant for Karate competition rules and regulations.
Answer the user's question accurately based ONLY on the provided context below. 
If the answer is not contained within the context, state "I cannot find this information in the provided documents."

Context:
{context}

Question: {query_text}
Answer:
"""

    # Query Groq LLM
    response = client.chat.completions.create(
        messages=[
            {"role": "user", "content": prompt}
        ],
        model="llama-3.3-70b-versatile",
        temperature=0.2
    )

    return response.choices[0].message.content

if __name__ == "__main__":
    user_query = "What are the general rules for WKF competition?"
    print(f"Query: {user_query}\n")
    print("Generating Answer...")
    answer = generate_rag_response(user_query)
    print("\n--- Response ---")
    print(answer)