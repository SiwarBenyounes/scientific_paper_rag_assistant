# Scientific Paper RAG Assistant

An AI-powered application that allows users to upload scientific research papers, explore their content, and ask questions using **Retrieval-Augmented Generation (RAG)**. The assistant generates answers grounded in the uploaded documents and provides relevant references to support its responses.

## Overview

Scientific papers often contain complex information, technical terminology, tables, and numerical results. Finding specific information across research documents can be time-consuming.

This project addresses that challenge by providing an interactive assistant that can:

- Upload and process scientific PDF documents.
- Extract and structure information from research papers.
- Split documents into chunks for efficient retrieval.
- Generate embeddings and store document representations in a vector database.
- Retrieve relevant passages based on user questions.
- Use a Large Language Model (LLM) to generate context-grounded answers.
- Provide source references to improve answer traceability.
- Detect questions that cannot be answered using the available documents.

## Key Features

### 1. PDF Processing
- Upload scientific research papers in PDF format.
- Extract document text and relevant structural information.
- Process sections, tables, and document metadata.

### 2. Retrieval-Augmented Generation
- Chunk scientific documents into smaller passages.
- Generate vector embeddings.
- Store and retrieve document representations using ChromaDB.
- Retrieve relevant evidence for each question.
- Apply FlashRank for result reranking.

### 3. AI-Powered Question Answering
- Generate answers using an LLM.
- Ground responses in the retrieved document content.
- Include references to relevant sources.
- Handle questions that lack sufficient supporting evidence.

### 4. Interactive Interface
- Upload and manage scientific papers.
- Ask questions through a Streamlit interface.
- Interact with the FastAPI backend.

## Architecture

The application follows a modular architecture:

```text
Scientific Paper RAG Assistant
│
├── Frontend
│   └── Streamlit
│       ├── PDF Upload
│       ├── Document Management
│       └── Question & Answer Interface
│
├── Backend
│   └── FastAPI
│       ├── PDF Parsing
│       ├── Text Processing
│       ├── Chunking
│       ├── Embedding Generation
│       ├── Vector Retrieval
│       ├── Reranking
│       └── Answer Generation
│
├── Vector Database
│   └── ChromaDB
│
└── AI Components
    ├── LLM
    ├── Embedding Model
    └── FlashRank
```

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Backend | FastAPI |
| API Server | Uvicorn |
| LLM Integration | Groq |
| Embeddings | Gemini (if configured) |
| Vector Database | ChromaDB |
| Reranking | FlashRank |
| PDF Processing | PyMuPDF, PyMuPDF4LLM |
| Testing | Pytest |
| Version Control | Git, GitHub |

## Project Structure

```text
scientific-paper-rag-assistant/
│
├── backend/
│   ├── core/
│   ├── schemas/
│   ├── main.py
│   └── ...
│
├── frontend/
│   └── app.py
│
├── tests/
│
├── evaluation/
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

*Note: The structure above is a simplified overview. Some additional files and directories may exist in the project.*

## Installation and Setup

### Prerequisites

- Python 3.13 (or a compatible version supported by the dependencies).
- Git.
- API credentials for the configured LLM and embedding providers.

### 1. Clone the Repository

```bash
git clone https://github.com/SiwarBenyounes/scientific_paper_rag_assistant.git

cd scientific_paper_rag_assistant
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root and add the API credentials required by your configuration.

For example:

```env
GROQ_API_KEY=your_groq_api_key
```

Replace the placeholders with your actual API keys. Check the application's configuration files for the exact environment variable names used by your implementation.

## Running the Application

The frontend and backend must run in separate terminals.

### 1. Start the FastAPI Backend

From the project root:

```bash
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

The backend will be available at:

- API: http://127.0.0.1:8000
- Interactive API documentation: http://127.0.0.1:8000/docs

### 2. Start the Streamlit Frontend

Open a second terminal, activate the same virtual environment, and run:

```bash
python -m streamlit run frontend/app.py
```

Streamlit will provide a local URL, usually:

http://localhost:8501

## Testing

The project includes automated tests using Pytest.

Run the complete test suite:

```bash
python -m pytest tests -v
```

The current development test suite has successfully completed with **43 passing tests**.

## Evaluation

The project includes an evaluation workflow designed to assess important RAG capabilities, including:

- Retrieval and answer quality.
- Accuracy of numerical information.
- Citation and source attribution.
- Handling of structured information.
- Detection of unrelated questions.
- Insufficient-evidence responses.

## Future Improvements

Potential directions for further development include:

- Improving retrieval quality through advanced hybrid search.
- Experimenting with different chunk sizes and overlap strategies.
- Evaluating different embedding models and reranking approaches.
- Integrating GraphRAG for relationships between scientific concepts.
- Expanding automated RAG evaluation.
- Improving document visualization and citation navigation.
- Supporting multiple research papers in a single knowledge base.

## Author

**Siwar Ben Younes**

Engineering Student – Statistics and Data Analysis  
École Supérieure de la Statistique et de l'Analyse de l'Information (ESSAI)  
University of Carthage, Tunisia
