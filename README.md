# 🤖 AI Chatbot with LangGraph & RAG

An AI-powered multi-utility chatbot built using **LangGraph**, **LangChain**, and **Streamlit**. The chatbot supports Retrieval-Augmented Generation (RAG), document-based question answering, web search, tool calling, conversation memory, and persistent multi-thread chat sessions.

---

## 🚀 Features

- 💬 Intelligent conversational AI with LangGraph state-based workflows
- 📄 Chat with uploaded PDF documents using Retrieval-Augmented Generation (RAG)
- 🔍 Semantic document retrieval using FAISS and Hugging Face Embeddings
- 🌐 Integrated Web Search for real-time information
- 🧮 Built-in Calculator Tool
- 📈 Real-time Stock Price Retrieval
- 🧠 Long-term conversation memory
- 💾 Persistent chat sessions using SQLite checkpoints
- 🔄 Multi-thread conversation management
- ⚡ Fast and responsive Streamlit interface

---

## 🏗️ Architecture

```
                  User
                    │
                    ▼
            Streamlit Frontend
                    │
                    ▼
             LangGraph Workflow
                    │
     ┌──────────────┼──────────────┐
     │              │              │
     ▼              ▼              ▼
   RAG          Tool Calling     Memory
     │              │              │
     ▼              ▼              ▼
 FAISS         Web Search      SQLite
 Embeddings    Calculator      Checkpoints
 PDF Search    Stock Tool
```

---

## 🛠️ Tech Stack

- Python
- LangGraph
- LangChain
- Streamlit
- Hugging Face Embeddings
- FAISS
- SQLite
- Tavily Search API
- Mistral AI / OpenAI (Configurable)

---

## 📂 Project Structure

```
AI-Chatbot/
│
├── bwa_frontend.py
├── bwa_backend.py
├── requirements.txt
├── chatbot.db
├── images/
├── .env
└── README.md
```

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/your-username/AI-Chatbot.git

cd AI-Chatbot
```

### Create Virtual Environment

```bash
python -m venv myenv
```

### Activate Environment

Windows

```bash
myenv\Scripts\activate
```

Linux / Mac

```bash
source myenv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Create a `.env` file.

```env
OPENAI_API_KEY=your_api_key

TAVILY_API_KEY=your_api_key

LANGCHAIN_API_KEY=your_api_key
```

---

## ▶️ Run Application

```bash
streamlit run bwa_frontend.py
```

---

## 💡 How It Works

1. User uploads PDF documents.
2. Documents are chunked and embedded.
3. Embeddings are stored in FAISS.
4. User asks a question.
5. LangGraph determines the next action.
6. Relevant context is retrieved.
7. LLM generates an accurate response.
8. Conversation memory is saved using SQLite.

---

## 📸 Screenshots

Add screenshots here.

```
images/chat.png
images/workflow.png
```

---

## 📈 Key Highlights

- Multi-Agent Workflow using LangGraph
- Retrieval-Augmented Generation (RAG)
- Semantic Search with FAISS
- Context-aware Responses
- Persistent Conversation Memory
- Multi-thread Chat Sessions
- Tool Calling
- Low Response Latency
- Modular & Scalable Architecture

---

## 🎯 Future Improvements

- Voice Assistant
- Image Understanding
- Multi-modal RAG
- Authentication
- PostgreSQL Memory Store
- Docker Deployment
- AWS Deployment
- Kubernetes Support

---

## 👨‍💻 Author

**Rishit Vohra**

GitHub: https://github.com/vohrarishit

LinkedIn: *(Add your LinkedIn profile here)*

---

## ⭐ If you found this project helpful, don't forget to star the repository!
