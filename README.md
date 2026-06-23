# HRify — AI-Powered HR Policy Assistant

HRify is an intelligent HR chatbot that answers employee questions based on a company's actual HR policy document. Built with RAG (Retrieval-Augmented Generation) architecture.

## What It Does
- Answers employee questions about leave, benefits, policies, and procedures
- Searches the company HR document before answering — not generic knowledge
- Detects intent intelligently — only searches when needed
- Responds via a clean chat interface

## Tech Stack
- **LangChain** — AI orchestration framework
- **Ollama** — local LLM runner
- **gemma3:4b** — chat model
- **ChromaDB** — vector database
- **FastAPI** — backend API
- **HTML/CSS/JS** — frontend chat UI

## Project Structure

## Project Structure
sakan/

├── app/

│   ├── init.py

│   ├── api.py         ← FastAPI backend

│   ├── main.py        ← terminal interface

│   └── rag.py         ← RAG pipeline

├── .env               ← API keys (not included)

├── hr_policy.pdf      ← your HR document

└── index.html         ← chat UI


## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Install and start Ollama
Download from https://ollama.com and pull the required models:
```bash
ollama pull gemma3:4b
ollama pull embeddinggemma
```

### 3. Add your HR document
Place your HR policy PDF in the root folder and name it `hr_policy.pdf`

### 4. Build the knowledge base
```bash
python app/rag.py
```

### 5. Start the API
```bash
python -m uvicorn app.api:app --reload
```

### 6. Open the chat UI
Open `index.html` in your browser.

## Planned Features
- WhatsApp Business API integration
- Multi-document support
- User authentication
- Conversation history storage

