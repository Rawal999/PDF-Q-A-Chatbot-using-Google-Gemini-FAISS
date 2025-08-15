# PDF-Q-A-Chatbot-using-Google-Gemini-FAISS
ChatPDF is an AI-powered chatbot that allows users to ask questions from multiple PDF documents. Using retrieval-augmented generation (RAG), the bot extracts relevant text chunks, converts them into embeddings, stores them in FAISS vector database, and answers questions using Google Gemini 1.5. 


# ChatPDF: RAG-Based AI Chatbot for PDFs

ChatPDF is a **Retrieval-Augmented Generation (RAG)** chatbot that lets you ask questions from multiple PDF documents. It uses **Google Gemini embeddings**, **FAISS** for vector storage, and **LangChain** for chaining the QA process.

---

## Features
- Upload multiple PDF files and process them automatically.
- Text chunking to handle large documents efficiently.
- Embedding creation using Google Gemini 1.5.
- Local FAISS vector store for similarity search.
- AI-powered conversational QA using LangChain.
- Keeps conversation history and allows CSV export.
- Built with a **Streamlit** user-friendly interface.




---

## Installation

```bash
# Clone the repo
git clone https://github.com/yourusername/chatpdf.git
cd chatpdf

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Create .env file and add your Google API key
echo "GOOGLE_API_KEY=your_api_key" > .env
