import os
from src.ingester import DocumentIngester
from src.retriever import VectorRetriever
from src.generator import ResponseGenerator

def main():
    # 1. Settings
    PDF_PATH = "data/attention.pdf"
    QUERY = "Explain the advantage of the Transformer architecture over RNNs and CNNs mentioned in the paper."

    # Initializes components
    ingester = DocumentIngester()
    retriever = VectorRetriever()
    generator = ResponseGenerator(model_name="phi3")

    # 2. Ingestion (only if DB doesn't exist)
    if not os.path.exists("./chroma_db"):
        docs = ingester.extract_documents(PDF_PATH)
        vector_db = retriever.create_vector_store(docs)
    else:
        vector_db = retriever.get_existing_store()

    # 3. Retrieval
    print(f"--- Searching for: {QUERY} ---")
    relevant_docs = vector_db.similarity_search(QUERY, k=3)
    context = "\n".join([doc.page_content for doc in relevant_docs])

    # 4. Generation
    print("--- Generating Answer ---")
    answer = generator.get_answer(context, QUERY)
    
    print("\nPROMPT ANSWER:\n", answer)

if __name__ == "__main__":
    main()