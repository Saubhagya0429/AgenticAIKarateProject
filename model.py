import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DB_FAISS_PATH = "vectorstore/db_faiss"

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

def query_pdf_data(query_text, top_k=5):
    db = load_vector_db()
    docs = db.similarity_search(query_text, k=top_k)
    
    print(f"\nQuery: {query_text}\n")
    print("=" * 50)
    for idx, doc in enumerate(docs, 1):
        source = doc.metadata.get('source', 'Unknown')
        page = doc.metadata.get('page', 'Unknown')
        print(f"\n[Result {idx}] - Source: {source} (Page: {page})")
        print("-" * 50)
        print(doc.page_content.strip())
        print("=" * 50)

if __name__ == "__main__":
    user_query = "What are the general rules for WKF competition?"
    query_pdf_data(user_query)