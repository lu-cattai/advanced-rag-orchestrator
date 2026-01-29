from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

class DocumentIngester:
    def __init__(self, chunk_size=1000, chunk_overlap=150):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " "]
        )

    def extract_documents(self, file_path):
        print(f"--- Loading document: {file_path} ---")
        loader = PyPDFLoader(file_path)
        return loader.load_and_split(text_splitter=self.splitter)