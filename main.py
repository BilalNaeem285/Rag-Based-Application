import os
import sys
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader

from sentence_transformers import SentenceTransformer

from chromadb import PersistentClient

import google.generativeai as genai

from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))


def load_pdf(path):
    print("Loading PDF...")
    loader = PyPDFLoader(path)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages.")
    return documents


def split_text(documents):
    print("Splitting text into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.")
    return chunks


def create_embeddings(text_chunks):
    print("Generating embeddings...")
    model = SentenceTransformer("all-mpnet-base-v2")

    texts = [chunk.page_content for chunk in text_chunks]
    embeddings = model.encode(texts, batch_size=16, show_progress_bar=True)

    print("Embeddings generated!")
    return embeddings


def store_in_chromadb(text_chunks, embeddings):
    print("Storing in ChromaDB...")

    client = PersistentClient(path="vector_db")
    collection = client.get_or_create_collection(name="book_collection")

    ids = [str(i) for i in range(len(text_chunks))]

    collection.add(
        ids=ids,
        documents=[chunk.page_content for chunk in text_chunks],
        embeddings=embeddings
    )

    print("Stored in database successfully!")
    return collection


def query_vector_db(collection, query, top_k=5):
    print("Searching for relevant text...")

    model = SentenceTransformer("all-mpnet-base-v2")
    query_embedding = model.encode(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    if not results["documents"] or len(results["documents"][0]) == 0:
        return ["No relevant information found."]

    return results["documents"][0]


def ask_gemini(question, context):
    model = genai.GenerativeModel("gemini-2.5-flash")

    prompt = f"""
    You are an expert summarizer.

    Use ONLY the information in the provided context to answer the user's question.
    If the information is not found in context, say "I do not have enough information."

    CONTEXT:
    {context}

    QUESTION:
    {question}
    """

    response = model.generate_content(prompt)
    return response.text



def interactive_mode():
    pdf_path = "data/book.pdf"

    if not os.path.exists("vector_db"):
        documents = load_pdf(pdf_path)
        chunks = split_text(documents)
        embeddings = create_embeddings(chunks)
        collection = store_in_chromadb(chunks, embeddings)
    else:
        client = PersistentClient(path="vector_db")
        collection = client.get_collection("book_collection")

    print("\n✅ RAG System Ready!")
    print("📘 Type your question (or 'exit' to quit)\n")

    while True:
        q = input("❓ Ask a question: ")
        if q.lower() == "exit":
            break

        docs = query_vector_db(collection, q, top_k=5)
        context = "\n".join(docs)
        answer = ask_gemini(q, context)

        print("\n📌 Answer:")
        print(answer)
        print("\n" + "-" * 80 + "\n")


if __name__ == "__main__":
    
    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
        client = PersistentClient(path="vector_db")
        collection = client.get_collection("book_collection")

        docs = query_vector_db(collection, q, top_k=5)
        context = "\n".join(docs)
        answer = ask_gemini(q, context)

        print(f"Answer: {answer}", flush=True)

    else:
        interactive_mode()
