# EquityAI — Intelligent Article Research Assistant

**Turn web articles into answers.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)
![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?logo=google&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector_Search-FAISS-0F766E)

## Overview

EquityAI is an intelligent Generative AI research assistant that transforms web articles into a searchable knowledge base, enabling users to ask natural-language questions and receive context-aware, source-backed answers. Built using Retrieval-Augmented Generation (RAG), Google Gemini, LangChain, FAISS and Streamlit, the application supports article research across multiple domains, including technology, science, education, business and current affairs.

### 🚀 Live Demo

[![Launch Application](https://img.shields.io/badge/Live_Demo-Launch_Application-0F766E?style=for-the-badge&logo=streamlit&logoColor=white)](https://equityai-intelligent-financial-news-research-assistant-4i92a7t.streamlit.app/)

Experience the application by adding article URLs, indexing their content and generating AI-powered answers with source attribution.

## Key Features

- **Multi-URL article ingestion:** Process multiple web article links in one research session.
- **Semantic search:** Retrieve relevant text passages using Gemini embeddings and FAISS.
- **Source-based question answering:** Generate answers from retrieved article content using a Stuff-based RAG chain.
- **Structured responses:** Display a direct answer, contextual summary and key takeaways.
- **Source attribution:** Display cited article URLs for independent verification.
- **Retrieval transparency:** Inspect retrieved chunks, L2 distances and raw chain outputs.
- **Interactive dashboard:** View indexed articles, processing progress, response latency and model configuration in a responsive Streamlit interface.
- **Local vector persistence:** Save and reuse a FAISS index without re-embedding articles for every question.

## System Architecture

```mermaid
flowchart TD
    A[Web Article URLs] --> B[Article Content Extraction]
    B --> C[Recursive Text Splitting]
    C --> D[Gemini Embeddings]
    D --> E[(FAISS Vector Store)]
    F[User Question] --> G[Query Embedding]
    G --> H[Semantic Similarity Search]
    E --> H
    H --> I[Top 4 Relevant Chunks]
    I --> J[Stuff Chain]
    F --> J
    J --> K[Gemini Flash-Lite]
    K --> L[Structured Answer and Sources]
    L --> M[Streamlit Dashboard]
```

### How It Works

1. **Ingestion:** `UnstructuredURLLoader` extracts text from the supplied article URLs.
2. **Chunking:** `RecursiveCharacterTextSplitter` divides the text into overlapping chunks while preserving source metadata.
3. **Embedding:** Google Gemini converts each chunk into a 768-dimensional vector.
4. **Indexing:** FAISS stores the normalized vectors locally for similarity search.
5. **Retrieval:** The user's question is embedded and compared against the indexed vectors to retrieve the four most relevant chunks, when available.
6. **Augmentation:** The Stuff chain combines the retrieved passages and the question into a single prompt.
7. **Generation:** Gemini Flash-Lite generates a structured answer based on the supplied evidence, with source URLs where available.
8. **Presentation:** Streamlit displays the answer, citations, retrieved passages and execution details.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Web interface | Streamlit, HTML, CSS, SVG |
| GenAI orchestration | LangChain |
| Language model | Gemini Flash-Lite (`gemini-flash-lite-latest`) |
| Embedding model | `models/gemini-embedding-001` |
| Vector store | FAISS |
| Document loader | UnstructuredURLLoader |
| Text splitter | RecursiveCharacterTextSplitter |
| Article previews | Requests, Beautiful Soup |
| Document combining strategy | Stuff |
| Configuration | python-dotenv |

## RAG Configuration

| Parameter | Value |
|---|---|
| Chunk size | 1,000 characters |
| Chunk overlap | 200 characters |
| Embedding dimensions | 768 |
| Top-k retrieval | 4 |
| Vector normalization | L2 normalization |
| LLM temperature | 0.0 |
| Index storage | Local FAISS index |

### Why the Stuff Chain?

The initial implementation explored Map-Reduce, which processes retrieved passages separately before combining their intermediate outputs. The final implementation uses Stuff to provide the selected passages together in a single answer-generation prompt.

For a small top-k retrieval set, this simplifies the generation pipeline, reduces LLM calls and can lower response latency. It also avoids a separate reduction stage that may discard relevant evidence. The trade-off is that the combined context must fit within the model's context window.

## Application Workflow

1. Paste one or more accessible article URLs into **Article Sources**.
2. Click **Index Articles** and allow the application to extract, split, embed and index their content.
3. Enter a natural-language question about the indexed articles.
4. Click **Generate Answer**.
5. Explore the generated answer, key takeaways, cited sources, retrieved chunks and debug details.

Example questions:

- What are the main findings of this article?
- What technology is discussed in the article?
- Summarize the key developments reported across these articles.
- Compare the information provided by the two sources.

## Project Structure

```text
EquityAI/
├── main.py                 # Streamlit application and RAG pipeline
├── project.ipynb           # RAG experiments and development notebook
├── requirements.txt        # Python dependencies
├── .streamlit/
│   └── config.toml         # Streamlit configuration
├── .gitignore              # Excluded local files and secrets
└── README.md               # Project documentation
```

Additional experimental notebooks or sample data may also be included in the repository. The local `.env`, virtual environment and generated FAISS index should not be committed.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Nazik2020/EquityAI-Intelligent-Financial-News-Research-Assistant.git
cd EquityAI-Intelligent-Financial-News-Research-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Create an API key in [Google AI Studio](https://aistudio.google.com/app/apikey). Create a `.env` file in the project root and add:

```dotenv
GOOGLE_API_KEY=your_google_api_key_here
```

Never commit API keys or secret files to GitHub. For Streamlit Community Cloud, configure `GOOGLE_API_KEY` using the application's secrets settings instead.

### 5. Launch the application

```bash
streamlit run main.py
```

Open the local URL displayed in your terminal, usually `http://localhost:8501`.

## Limitations and Responsible Use

- Content extraction may fail for paywalled, authentication-protected, dynamically rendered or restricted websites.
- Answer quality depends on article quality, retrieval relevance and model reliability. Source links are provided for verification; they do not guarantee correctness.
- Answers reflect indexed article content and may not represent current information. The application is not a live market data service or financial advice tool.
- Gemini API availability, network connectivity and usage limits may affect response times or functionality.
- The local FAISS index is intended for trusted, single-user development. Do not load untrusted index files. A public multi-user deployment requires isolated indexes and safe URL validation to protect against server-side request forgery.

## Future Improvements

- Improved article extraction and removal of navigation, advertisements and unrelated content.
- Broader RAG evaluation covering retrieval quality, answer faithfulness, citation accuracy and latency.
- Research history, saved collections and exportable summaries.
- Hybrid retrieval and reranking for larger document collections.
- Improved API retry handling, URL validation and per-user index isolation.

## Acknowledgements

Inspired by the Codebasics Generative AI course and its Equity News Research Tool project. This implementation adapts the learning project with Gemini embeddings, FAISS, a Stuff-based retrieval chain, structured answers and a custom Streamlit dashboard.

## Author

**Mohamed Nazik** — Computer Science undergraduate and Microsoft Student Ambassador.

[GitHub — Nazik2020](https://github.com/Nazik2020)
