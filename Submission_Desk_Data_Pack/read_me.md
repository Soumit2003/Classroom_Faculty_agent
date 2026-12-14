# Submission Desk — CS201 Intelligent Academic Workspace

A local-first academic workspace built with Streamlit, LangChain, and Ollama that handles student policy Q&A (RAG), multi-channel submission triage, TA-to-Professor escalation, and rubric-grounded draft grading with human-in-the-loop approval.

## Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) installed and running locally

## Quick Start (3 Commands)

1. **Pull the required local LLM and embedding models:**
   ```bash
   ollama pull llama3 && ollama pull nomic-embed-text
   ```

2. **Install Python dependencies:**
   ```bash
   pip install streamlit pandas langchain langchain-core langchain-community langchain-text-splitters langchain-ollama pypdf python-docx openpyxl fpdf2 rapidocr-onnxruntime pymupdf
   ```

3. **Run the application:**
   ```bash
   streamlit run agent.py
   ```
