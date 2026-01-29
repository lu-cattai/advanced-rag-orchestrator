# Advanced RAG Orchestrator: High-Precision Document Intelligence

## 📌 Overview
This repository contains a production-ready **Retrieval-Augmented Generation (RAG)** pipeline. Unlike basic RAG tutorials, this project focuses on **high-precision retrieval** and **hallucination reduction** through advanced chunking and evaluation strategies.

It was designed to bridge the gap between static LLM knowledge and dynamic, private technical documentation.

## 🛠️ Tech Stack
- **Language:** Python 3.10+
- **Orchestration:** LangChain
- **Vector Database:** ChromaDB
- **Embeddings:** Sentence-Transformers (HuggingFace)
- **LLM Integration:** OpenAI GPT-4 / Anthropic Claude (via API) or Phi-3 (via Ollama)

## 🚀 Key Features
- **Semantic Chunking:** Uses recursive character splitting with strategic overlap to maintain context integrity.
- **Efficient Vector Storage:** Implements local persistent storage with ChromaDB for fast similarity searches.
- **Grounding & Faithfulness:** Engineered prompts to enforce the "Answer only based on context" rule, significantly reducing model hallucinations.
- **Modular Architecture:** Clean code following SOLID principles, allowing easy swap of embedding models or vector providers.

## 📊 Performance & Evaluation
This project implements a quantitative evaluation layer to assess:
1. **Context Precision:** Is the retrieved chunk actually relevant?
2. **Faithfulness:** Does the answer stay true to the retrieved context?

## 💻 How to Run
1. Clone the repo: `git clone https://github.com/lu-cattai/advanced-rag-orchestrator`
2. Install dependencies: `pip install -r requirements.txt`
3. Add your data to `/data`
4. Run: `python main.py`

---
*Developed by Luísa Cattai as part of a technical portfolio in AI Engineering.*