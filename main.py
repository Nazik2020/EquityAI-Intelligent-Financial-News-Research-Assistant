"""
Equity News Research Tool — Streamlit Web Application
-----------------------------------------------------
An AI-powered financial news research assistant built with:
- LangChain (document loading, chunking, RAG chain with source citations)
- Google Gemini (gemini-flash-lite-latest for Q&A + gemini-embedding-001 for vectors)
- FAISS (local vector database for fast semantic similarity search)
"""

import html
import os
import re
import shutil
import time
from urllib.parse import urljoin, urlparse

import requests
import streamlit as st
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from langchain_classic.chains import RetrievalQAWithSourcesChain
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load GOOGLE_API_KEY from the .env file into environment variables
load_dotenv()

# ---------------------------------------------------------------------------
# App Configuration & Constants
# ---------------------------------------------------------------------------
INDEX_DIR = "faiss_index_gemini"
LLM_MODEL = "gemini-flash-lite-latest"
EMBEDDING_MODEL = "models/gemini-embedding-001"
EMBEDDING_DIM = 768
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4

# Must be the very first Streamlit command in the script
st.set_page_config(
    page_title="Equity News Research Tool",
    page_icon=":material/trending_up:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Standard SVG Icons (Crisp vector icons instead of default emojis)
# ---------------------------------------------------------------------------
ICONS = {
    "logo": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0f766e" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/></svg>',
    "link": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#0f766e" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>',
    "file": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#0f766e" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>',
    "sparkle": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0f766e" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/></svg>',
    "layers": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#0f766e" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "cpu": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#0f766e" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/></svg>',
    "info": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#0f766e" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>',
    "check": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#059669" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>',
    "external": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#64748b" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg>',
    "clock": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#d97706" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>',
    "db": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#4f46e5" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/></svg>',
    "gemini": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none"><defs><linearGradient id="gemGrad" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" stop-color="#4285F4"/><stop offset="50%" stop-color="#9B72CB"/><stop offset="100%" stop-color="#D96570"/></linearGradient></defs><path d="M12 2C12.3 7.3 16.7 11.7 22 12C16.7 12.3 12.3 16.7 12 22C11.7 16.7 7.3 12.3 2 12C7.3 11.7 11.7 7.3 12 2Z" fill="url(#gemGrad)"/></svg>',
    "chart_bars": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#0f766e" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
}

# ---------------------------------------------------------------------------
# Custom CSS (Desktop 3-column Fintech UI + Full Mobile Responsiveness)
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Page background and clean padding */
    .stApp {
        background-color: #f4f7f9;
        color: #0f172a;
    }
    .block-container,
    div[data-testid="stMainBlockContainer"] {
        padding-top: 4.5rem !important;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }

    /* Top navigation bar */
    .top-bar {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.85rem 1.35rem;
        margin-bottom: 1.15rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
        flex-wrap: wrap;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .brand-wrap {
        display: flex;
        align-items: center;
        gap: 0.65rem;
    }
    .brand-icon-box {
        width: 36px;
        height: 36px;
        background-color: #ecfdf5;
        border: 1px solid #a7f3d0;
        border-radius: 9px;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .brand-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0;
        line-height: 1.2;
    }
    .brand-sub {
        font-size: 0.78rem;
        color: #64748b;
        margin: 0;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        background-color: #ecfdf5;
        color: #047857;
        border: 1px solid #a7f3d0;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        white-space: nowrap;
    }
    .status-pill-idle {
        background-color: #f8fafc;
        color: #475569;
        border: 1px solid #cbd5e1;
    }

    /* Native Streamlit bordered containers styled as crisp white cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }

    /* Card section headers with SVG icon alignment */
    .card-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin-bottom: 0.35rem;
    }
    .card-title-wrap {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f172a;
    }
    .card-desc {
        font-size: 0.84rem;
        color: #64748b;
        margin-bottom: 0.75rem;
    }

    /* Indexed article mini-cards with thumbnail image + title + badge */
    .article-item {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.6rem 0.7rem;
        margin-bottom: 0.6rem;
        display: flex;
        align-items: center;
        gap: 0.7rem;
    }
    .article-thumb {
        width: 56px;
        height: 56px;
        border-radius: 8px;
        object-fit: cover;
        flex-shrink: 0;
        border: 1px solid #e2e8f0;
        background-color: #ecfdf5;
    }
    .article-thumb-fallback {
        width: 56px;
        height: 56px;
        border-radius: 8px;
        flex-shrink: 0;
        background-color: #ecfdf5;
        border: 1px solid #a7f3d0;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .article-meta {
        flex: 1;
        min-width: 0;
    }
    .stMarkdown a.article-title,
    .article-title {
        font-size: 0.82rem;
        font-weight: 600;
        color: #0f172a !important;
        line-height: 1.35;
        margin: 0 0 0.25rem 0;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        text-decoration: none !important;
    }
    .stMarkdown a.article-title:hover,
    .article-title:hover {
        color: #0f766e !important;
        text-decoration: underline !important;
    }
    .article-bottom {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.4rem;
        flex-wrap: wrap;
    }
    .article-domain {
        font-size: 0.74rem;
        color: #64748b;
        word-break: break-word;
    }
    .indexed-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.22rem;
        font-size: 0.7rem;
        font-weight: 600;
        color: #047857;
        background-color: #ecfdf5;
        border: 1px solid #a7f3d0;
        padding: 0.08rem 0.42rem;
        border-radius: 999px;
        white-space: nowrap;
    }

    /* AI Answer card, structured headline, summary & Key Takeaways box */
    .answer-box {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        color: #0f172a;
        margin-top: 0.55rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .answer-headline {
        font-size: 1.03rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.45;
        margin: 0 0 0.65rem 0;
    }
    .answer-summary {
        font-size: 0.91rem;
        color: #334155;
        line-height: 1.62;
        margin: 0 0 0.95rem 0;
    }
    .takeaways-card {
        background-color: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 10px;
        padding: 0.9rem 1.05rem;
    }
    .takeaways-title {
        display: flex;
        align-items: center;
        gap: 0.45rem;
        font-size: 0.9rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0 0 0.5rem 0;
    }
    .takeaways-list {
        margin: 0;
        padding-left: 1.15rem;
        color: #1e293b;
        font-size: 0.87rem;
        line-height: 1.6;
    }
    .takeaways-list li::marker {
        color: #10b981;
    }

    /* Source cards grid (responsive: wraps automatically on mobile) */
    .sources-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
        gap: 0.65rem;
        margin-top: 0.5rem;
    }
    .stMarkdown a.source-card,
    .source-card {
        display: block;
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.75rem 0.85rem;
        text-decoration: none !important;
        transition: border-color 0.15s ease, background-color 0.15s ease, transform 0.15s ease;
    }
    .stMarkdown a.source-card:hover,
    .source-card:hover {
        border-color: #0f766e;
        background-color: #f0fdfa;
        transform: translateY(-1px);
    }
    .source-card-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.45rem;
        margin-bottom: 0.4rem;
    }
    .source-brand {
        display: flex;
        align-items: center;
        gap: 0.45rem;
        min-width: 0;
    }
    .source-monogram {
        width: 22px;
        height: 22px;
        border-radius: 5px;
        background-color: #ecfdf5;
        border: 1px solid #a7f3d0;
        color: #047857;
        font-size: 0.65rem;
        font-weight: 700;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .source-domain {
        font-size: 0.78rem;
        font-weight: 600;
        color: #475569;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    .source-url {
        font-size: 0.81rem;
        font-weight: 600;
        color: #0f172a;
        line-height: 1.35;
        margin: 0;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }

    /* Connected Pipeline stepper + 3 mini metrics */
    .stepper {
        position: relative;
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 0.25rem;
        margin: 0.75rem 0 0.9rem 0;
    }
    .stepper::before {
        content: "";
        position: absolute;
        top: 12px;
        left: 12%;
        right: 12%;
        height: 2px;
        background-color: #cbd5e1;
        z-index: 0;
    }
    .step-item {
        position: relative;
        z-index: 1;
        text-align: center;
        flex: 1;
    }
    .step-dot {
        width: 26px;
        height: 26px;
        border-radius: 999px;
        margin: 0 auto 0.28rem auto;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.72rem;
        font-weight: 700;
    }
    .step-done {
        background-color: #10b981;
        border: 2px solid #10b981;
        color: #ffffff;
    }
    .step-pending {
        background-color: #ffffff;
        border: 2px solid #cbd5e1;
        color: #64748b;
    }
    .step-label {
        font-size: 0.72rem;
        font-weight: 600;
        color: #334155;
        line-height: 1.2;
    }
    .mini-stats-row {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.45rem;
        padding-top: 0.6rem;
        border-top: 1px solid #f1f5f9;
    }
    .mini-stat {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.42rem 0.35rem;
        text-align: center;
    }
    .mini-stat-val {
        font-size: 0.86rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0;
    }
    .mini-stat-lbl {
        font-size: 0.68rem;
        color: #64748b;
        margin: 0;
    }

    /* Model Stack table rows with inline brand icons */
    .stack-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.42rem 0;
        border-bottom: 1px solid #f1f5f9;
        font-size: 0.83rem;
        gap: 0.5rem;
    }
    .stack-row:last-child {
        border-bottom: none;
    }
    .stack-key {
        color: #64748b;
        font-weight: 500;
    }
    .stack-val {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        color: #0f172a;
        font-weight: 600;
        text-align: right;
    }

    /* System Overview 2x2 stat grid */
    .stats-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 0.6rem;
        margin-top: 0.5rem;
    }
    .stat-tile {
        border-radius: 10px;
        padding: 0.75rem 0.5rem;
        text-align: center;
        border: 1px solid #e2e8f0;
    }
    .stat-green { background-color: #ecfdf5; border-color: #a7f3d0; }
    .stat-indigo { background-color: #eef2ff; border-color: #c7d2fe; }
    .stat-slate { background-color: #f8fafc; border-color: #e2e8f0; }
    .stat-amber { background-color: #fffbeb; border-color: #fde68a; }
    .stat-num {
        font-size: 1.25rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0.2rem 0 0 0;
    }
    .stat-label {
        font-size: 0.74rem;
        color: #475569;
        margin: 0;
    }

    /* Touch-friendly buttons */
    .stButton > button {
        min-height: 42px;
        border-radius: 8px;
        font-weight: 600;
    }

    /* Sleek emerald gradient for interactive progress bars */
    div[data-testid="stProgress"] > div > div > div > div {
        background: linear-gradient(90deg, #0f766e 0%, #10b981 100%) !important;
        border-radius: 999px;
    }

    /* Tabs overflow smoothly on narrow screens */
    div[data-baseweb="tab-list"] {
        overflow-x: auto;
        scrollbar-width: none;
    }

    /* ---------------- MOBILE & TABLET RESPONSIVENESS ---------------- */
    @media (max-width: 960px) {
        /* Stack the 3 dashboard columns vertically on tablets & phones */
        div[data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
            gap: 0.85rem !important;
        }
        div[data-testid="stColumn"] {
            width: 100% !important;
            flex: 1 1 100% !important;
        }
    }

    @media (max-width: 640px) {
        .block-container,
        div[data-testid="stMainBlockContainer"] {
            padding-left: 0.75rem;
            padding-right: 0.75rem;
            padding-top: 4.5rem !important;
        }
        .top-bar {
            padding: 0.75rem 1rem;
        }
        .brand-title {
            font-size: 1.05rem;
        }
        .sources-grid {
            grid-template-columns: 1fr;
        }
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Model & Vector Store Helpers
# ---------------------------------------------------------------------------
@st.cache_resource
def get_llm() -> ChatGoogleGenerativeAI:
    """Create and cache the Gemini chat model (temperature=0 for deterministic answers)."""
    return ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0.0)


@st.cache_resource
def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Create and cache the Gemini embedding model (768 dimensions)."""
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        output_dimensionality=EMBEDDING_DIM,
    )


def load_existing_index_metadata(embeddings: GoogleGenerativeAIEmbeddings) -> tuple[list[str], int]:
    """
    If faiss_index_gemini already exists on disk (e.g., from a previous run),
    read its stored chunk count and unique source URLs so the UI displays real stats on startup.
    """
    if not os.path.exists(INDEX_DIR):
        return [], 0
    try:
        vs = FAISS.load_local(
            INDEX_DIR,
            embeddings,
            normalize_L2=True,
            allow_dangerous_deserialization=True,
        )
        urls = sorted({
            doc.metadata.get("source", "").strip()
            for doc in vs.docstore._dict.values()
            if doc.metadata.get("source")
        })
        return urls, int(vs.index.ntotal)
    except Exception:
        return [], 0


# ---------------------------------------------------------------------------
# Structured Financial Answer Prompt & Parsing Helpers
# ---------------------------------------------------------------------------
STRUCTURED_QA_PROMPT = PromptTemplate(
    input_variables=["question", "summaries"],
    template=(
        "You are an expert equity and financial news research analyst.\n"
        "Use ONLY the provided article excerpts below to answer the user's question.\n"
        "If the answer is not present in the excerpts, say you don't know based on the provided articles—do not invent facts.\n"
        "ALWAYS return a \"SOURCES:\" line at the very end listing the exact source URL(s) used.\n\n"
        "Format your response strictly like this:\n"
        "FINAL ANSWER:\n"
        "HEADLINE: <One crisp sentence directly answering the question with key numbers/facts>\n"
        "SUMMARY: <2-3 concise sentences adding grounded context from the articles>\n"
        "TAKEAWAYS:\n"
        "- <Key takeaway 1>\n"
        "- <Key takeaway 2>\n"
        "- <Key takeaway 3>\n"
        "SOURCES: <comma-separated exact URL(s)>\n\n"
        "QUESTION: {question}\n"
        "=========\n"
        "{summaries}\n"
        "=========\n"
        "FINAL ANSWER:"
    ),
)


def parse_structured_answer(raw_answer: str) -> dict:
    """
    Parse Gemini's structured answer into headline, summary, and bullet takeaways
    so the UI can render an executive-grade AI Answer + Key Takeaways card.
    """
    cleaned = raw_answer.replace("FINAL ANSWER:", "").strip()
    headline = ""
    summary = ""
    takeaways: list[str] = []

    head_match = re.search(r"HEADLINE:\s*(.+?)(?=\nSUMMARY:|\nTAKEAWAYS:|\Z)", cleaned, re.DOTALL)
    sum_match = re.search(r"SUMMARY:\s*(.+?)(?=\nTAKEAWAYS:|\Z)", cleaned, re.DOTALL)
    tak_match = re.search(r"TAKEAWAYS:\s*(.+?)(?=\Z)", cleaned, re.DOTALL)

    if head_match:
        headline = head_match.group(1).strip()
    if sum_match:
        summary = sum_match.group(1).strip()
    if tak_match:
        for line in tak_match.group(1).splitlines():
            bullet = line.strip().lstrip("-*•").strip()
            if bullet:
                takeaways.append(bullet)

    # Graceful fallback if the model returned plain prose instead of labels
    if not headline and not summary:
        parts = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
        headline = parts[0] if parts else "No answer returned."
        summary = " ".join(parts[1:]) if len(parts) > 1 else ""

    return {"headline": headline, "summary": summary, "takeaways": takeaways}


def domain_monogram(domain: str) -> str:
    """Build a crisp 2-letter monogram badge from a domain name (e.g., moneycontrol -> MC)."""
    clean = domain.lower().replace("www.", "").split(".")[0]
    if not clean:
        return "SR"
    if len(clean) >= 2:
        return clean[:2].upper()
    return clean.upper()


def parse_sources(raw_sources: str) -> list[str]:
    """Split and deduplicate source URLs returned by RetrievalQAWithSourcesChain."""
    seen = set()
    cleaned_list = []
    for part in raw_sources.replace(",", "\n").splitlines():
        item = part.strip()
        if item and item.lower() != "none" and item not in seen:
            seen.add(item)
            cleaned_list.append(item)
    return cleaned_list


BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_article_preview(url: str) -> dict[str, str]:
    """
    Fetch an article's page title and OpenGraph thumbnail image (og:image)
    so Indexed Articles and Source cards look like rich news cards.
    Falls back cleanly if a site blocks requests or lacks an image.
    """
    domain = urlparse(url).netloc or "News Article"
    preview = {"title": domain, "image": ""}
    try:
        resp = requests.get(url, headers=BROWSER_HEADERS, timeout=6)
        if resp.status_code != 200:
            return preview

        soup = BeautifulSoup(resp.text, "html.parser")

        # Extract title from og:title first, then <title>
        og_title = soup.find("meta", property="og:title")
        if og_title and og_title.get("content"):
            preview["title"] = og_title["content"].strip()
        elif soup.title and soup.title.string:
            preview["title"] = soup.title.string.strip()

        # Extract thumbnail from og:image or twitter:image
        og_img = soup.find("meta", property="og:image") or soup.find("meta", attrs={"name": "twitter:image"})
        if og_img and og_img.get("content"):
            preview["image"] = urljoin(url, og_img["content"].strip())
    except Exception:
        pass
    return preview


def load_articles_cleanly(urls: list[str]) -> tuple[list[Document], list[str]]:
    """
    Fetch and extract clean text from URLs with browser-like headers so it works
    reliably both locally and on Streamlit Community Cloud.
    Falls back to UnstructuredURLLoader if needed, and skips empty pages.
    """
    loaded_docs: list[Document] = []
    failed_notes: list[str] = []

    for url in urls:
        text = ""
        try:
            resp = requests.get(url, headers=BROWSER_HEADERS, timeout=12)
            if resp.status_code == 200 and resp.text:
                soup = BeautifulSoup(resp.text, "html.parser")
                for tag in soup(["script", "style", "noscript", "svg", "header", "footer", "nav"]):
                    tag.decompose()

                # Prefer <article> or <main> paragraphs first; fallback to full cleaned body text
                container = soup.find("article") or soup.find("main") or soup
                paragraphs = [p.get_text(" ", strip=True) for p in container.find_all("p")]
                joined = "\n\n".join(p for p in paragraphs if len(p) > 25)
                text = joined if len(joined) >= 200 else soup.get_text("\n", strip=True)
            else:
                failed_notes.append(f"{urlparse(url).netloc or url}: HTTP {resp.status_code}")
        except Exception as exc:
            failed_notes.append(f"{urlparse(url).netloc or url}: {exc}")

        # Fallback to UnstructuredURLLoader with browser headers if BeautifulSoup got too little text
        if len(text.strip()) < 100:
            try:
                fallback = UnstructuredURLLoader(
                    urls=[url],
                    continue_on_failure=True,
                    headers=BROWSER_HEADERS,
                ).load()
                if fallback and fallback[0].page_content.strip():
                    text = fallback[0].page_content.strip()
            except Exception:
                pass

        if len(text.strip()) >= 50:
            loaded_docs.append(Document(page_content=text.strip(), metadata={"source": url}))
        elif not any(urlparse(url).netloc in note for note in failed_notes):
            failed_notes.append(f"{urlparse(url).netloc or url}: No readable text extracted (site may block cloud IPs)")

    return loaded_docs, failed_notes


# ---------------------------------------------------------------------------
# Initialize Environment, Models & Session State
# ---------------------------------------------------------------------------
# Support both local .env and Streamlit Community Cloud Secrets
if not os.getenv("GOOGLE_API_KEY"):
    try:
        if "GOOGLE_API_KEY" in st.secrets:
            os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
    except Exception:
        pass

if not os.getenv("GOOGLE_API_KEY"):
    st.error("GOOGLE_API_KEY is missing. Add it to your .env file (local) or Streamlit Secrets (cloud).")
    st.stop()

llm = get_llm()
embeddings = get_embeddings()

# Initialize session_state keys so data persists across Streamlit reruns
if "url_count" not in st.session_state:
    st.session_state.url_count = 3
if "indexed_urls" not in st.session_state or "chunk_count" not in st.session_state:
    saved_urls, saved_chunks = load_existing_index_metadata(embeddings)
    st.session_state.indexed_urls = saved_urls
    st.session_state.chunk_count = saved_chunks
if "last_latency" not in st.session_state:
    st.session_state.last_latency = None
if "last_query" not in st.session_state:
    st.session_state.last_query = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_chunks" not in st.session_state:
    st.session_state.last_chunks = []
if "index_notice" not in st.session_state:
    st.session_state.index_notice = ""

    
def reset_workspace() -> None:
    """Clear all URL inputs, saved FAISS index on disk, and Q&A results."""
    for k in list(st.session_state.keys()):
        if k.startswith("url_"):
            st.session_state[k] = ""

    shutil.rmtree(INDEX_DIR, ignore_errors=True)

    st.session_state.update({
        "url_count": 3,
        "indexed_urls": [],
        "chunk_count": 0,
        "last_latency": None,
        "last_query": "",
        "last_result": None,
        "last_chunks": [],
        "index_notice": "",
        "research_question": "",
    })


# ---------------------------------------------------------------------------
# Top Header Bar
# ---------------------------------------------------------------------------
index_ready = (
    os.path.exists(INDEX_DIR)
    and st.session_state.chunk_count > 0
)

pill_class = "status-pill" if index_ready else "status-pill status-pill-idle"
pill_text = "Index Ready" if index_ready else "Awaiting URLs"

header_col, reset_col = st.columns(
    [9, 1],
    vertical_alignment="center"
)

with header_col:
    st.markdown(f"""
    <div class="top-bar">
        <div class="brand-wrap">
            <div class="brand-icon-box">{ICONS["logo"]}</div>
            <div>
                <p class="brand-title">ArticleLens AI</p>
                <p class="brand-sub">LangChain + RAG + FAISS Vector Search</p>
            </div>
        </div>
        <span class="{pill_class}">
            {ICONS["check"] if index_ready else ""} {pill_text}
        </span>
    </div>
    """, unsafe_allow_html=True)

with reset_col:
    st.button(
        "Reset",
        icon=":material/refresh:",
        key="reset_workspace_btn",
        help="Clear URLs, FAISS index, and answers to start fresh",
        on_click=reset_workspace,
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
# 3-Column Responsive Dashboard Layout
# ---------------------------------------------------------------------------
col_left, col_center, col_right = st.columns([1.15, 2.2, 1.15], gap="medium")

# ================================ LEFT COLUMN ================================
with col_left:
    # Card 1: URL input boxes + Add URL / Index Articles buttons
    with st.container(border=True):
        st.markdown(
            f'<div class="card-header"><div class="card-title-wrap">{ICONS["link"]} Article Sources</div></div>'
            '<p class="card-desc">Add financial news URLs to build your knowledge base.</p>',
            unsafe_allow_html=True,
        )

        # Render dynamic URL input boxes
        urls = []
        for i in range(st.session_state.url_count):
            val = st.text_input(
                f"Article URL {i + 1}",
                placeholder="https://www.moneycontrol.com/news/...",
                key=f"url_{i}",
                label_visibility="collapsed",
            )
            if val.strip():
                urls.append(val.strip())

        b1, b2 = st.columns(2)
        with b1:
            if st.button("+ Add URL", use_container_width=True):
                if st.session_state.url_count < 10:
                    st.session_state.url_count += 1
                    st.rerun()
        with b2:
            index_clicked = st.button("Index Articles", type="primary", use_container_width=True)

        # Handle indexing pipeline with an interactive multi-step loader + progress bar
        if index_clicked:
            if not urls:
                st.warning("Please enter at least one valid URL first.")
            else:
                st.session_state.index_notice = ""
                with st.status("Indexing articles...", expanded=True) as status_box:
                    progress_bar = st.progress(0, text="0% — Preparing URLs...")
                    try:
                        index_start = time.perf_counter()

                        # 1. Scrape article text & URL metadata using browser headers
                        st.write("1/4 Loading article content from URLs...")
                        progress_bar.progress(15, text="15% — Scraping articles...")
                        data, failed_notes = load_articles_cleanly(urls)

                        if not data:
                            progress_bar.empty()
                            status_box.update(label="Indexing failed", state="error", expanded=True)
                            reason_msg = " | ".join(failed_notes) if failed_notes else "No readable text found."
                            st.error(
                                f"Could not extract content from those URLs ({reason_msg}). "
                                "Some websites block cloud server IPs—try another article URL."
                            )
                        else:
                            # 2. Fetch article thumbnails & titles for rich UI cards
                            st.write(f"2/4 Loaded {len(data)} article(s). Fetching titles & thumbnails...")
                            progress_bar.progress(40, text="40% — Fetching previews...")
                            loaded_urls = [doc.metadata["source"] for doc in data]
                            for u in loaded_urls:
                                fetch_article_preview(u)

                            # 3. Split into overlapping chunks while preserving source URL metadata
                            st.write(f"3/4 Splitting text into {CHUNK_SIZE}-char overlapping chunks...")
                            progress_bar.progress(65, text="65% — Splitting chunks...")
                            splitter = RecursiveCharacterTextSplitter(
                                chunk_size=CHUNK_SIZE,
                                chunk_overlap=CHUNK_OVERLAP,
                            )
                            docs = [d for d in splitter.split_documents(data) if d.page_content.strip()]

                            if not docs:
                                progress_bar.empty()
                                status_box.update(label="Indexing failed", state="error", expanded=True)
                                st.error("Articles loaded but produced 0 text chunks.")
                            else:
                                # 4. Embed chunks with Gemini and save locally into FAISS
                                st.write(f"4/4 Embedding {len(docs)} chunks (768 dims) into FAISS...")
                                progress_bar.progress(85, text="85% — Building FAISS vector index...")
                                vectorindex = FAISS.from_documents(
                                    docs,
                                    embeddings,
                                    normalize_L2=True,
                                )
                                vectorindex.save_local(INDEX_DIR)

                                elapsed = time.perf_counter() - index_start
                                progress_bar.progress(100, text="100% — Indexing complete!")
                                status_box.update(
                                    label=f"Indexed {len(loaded_urls)} article(s) into {len(docs)} chunks",
                                    state="complete",
                                    expanded=False,
                                )

                                # Update session state and refresh UI
                                st.session_state.indexed_urls = loaded_urls
                                st.session_state.chunk_count = len(docs)
                                st.session_state.last_query = ""
                                st.session_state.last_result = None
                                st.session_state.last_chunks = []
                                st.session_state.last_latency = None
                                note = f"Indexed {len(loaded_urls)} article(s) into {len(docs)} chunks in {elapsed:.1f}s."
                                if failed_notes:
                                    note += f" (Skipped: {', '.join(failed_notes)})"
                                st.session_state.index_notice = note
                                st.rerun()
                    except Exception as exc:
                        progress_bar.empty()
                        status_box.update(label="Indexing failed", state="error", expanded=True)
                        st.error(f"Indexing failed: {exc}")

        if st.session_state.index_notice:
            st.success(st.session_state.index_notice)

    # Card 2: List of currently indexed articles with thumbnail images
    with st.container(border=True):
        count = len(st.session_state.indexed_urls)
        st.markdown(
            f'<div class="card-header"><div class="card-title-wrap">{ICONS["file"]} Indexed Articles ({count})</div></div>',
            unsafe_allow_html=True,
        )
        if st.session_state.indexed_urls:
            for u in st.session_state.indexed_urls:
                preview = fetch_article_preview(u)
                domain = html.escape(urlparse(u).netloc or "source")
                safe_url = html.escape(u, quote=True)
                safe_title = html.escape(preview["title"])
                if preview["image"]:
                    safe_img = html.escape(preview["image"], quote=True)
                    thumb_html = f'<img class="article-thumb" src="{safe_img}" alt="Article thumbnail" onerror="this.style.display=\'none\'">'
                else:
                    thumb_html = f'<div class="article-thumb-fallback">{ICONS["file"]}</div>'

                st.markdown(
                    f"""
                    <div class="article-item">
                        {thumb_html}
                        <div class="article-meta">
                            <a class="article-title" href="{safe_url}" target="_blank">{safe_title}</a>
                            <div class="article-bottom">
                                <span class="article-domain">{domain}</span>
                                <span class="indexed-badge">{ICONS["check"]} Indexed</span>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No articles indexed yet. Add URLs above and click Index Articles.")

# =============================== CENTER COLUMN ===============================
with col_center:
    with st.container(border=True):
        st.markdown(
            f'<div class="card-header"><div class="card-title-wrap">{ICONS["sparkle"]} Ask a market question</div></div>'
            '<p class="card-desc">Get grounded, source-backed answers from your indexed financial news.</p>',
            unsafe_allow_html=True,
        )

        # Question input + Generate Answer button side-by-side (stacks on mobile)
        q_col, btn_col = st.columns([3.2, 1.3], gap="small")
        with q_col:
           query = st.text_input(
                  "Question",
                  placeholder="Ask anything about your indexed articles...",
                  label_visibility="collapsed",
                  key="research_question",
)
        with btn_col:
            ask_clicked = st.button("Generate Answer", type="primary", use_container_width=True)

        # Run RAG query with interactive multi-step loader + progress bar
        if ask_clicked or (query.strip() and query.strip() != st.session_state.last_query):
            if not query.strip():
                st.warning("Please type a question first.")
            elif not os.path.exists(INDEX_DIR):
                st.warning("No FAISS index found yet. Add URLs on the left and click Index Articles first.")
            else:
                with st.status("Running RAG pipeline...", expanded=True) as q_status:
                    q_progress = st.progress(0, text="0% — Loading FAISS vector store...")
                    try:
                        start_time = time.perf_counter()

                        # 1. Load saved FAISS vector store
                        st.write("1/3 Loading FAISS vector index...")
                        q_progress.progress(25, text="25% — Loading FAISS index...")
                        vectorstore = FAISS.load_local(
                            INDEX_DIR,
                            embeddings,
                            normalize_L2=True,
                            allow_dangerous_deserialization=True,
                        )

                        # 2. Fetch top-k chunks with similarity scores for the Retrieved Chunks tab
                        st.write(f"2/3 Searching top {TOP_K} semantic chunks...")
                        q_progress.progress(55, text="55% — Retrieving relevant chunks...")
                        chunks_with_scores = vectorstore.similarity_search_with_score(query, k=TOP_K)

                        # 3. Build and invoke the Stuff RAG chain with our structured financial analyst prompt
                        st.write("3/3 Synthesizing grounded answer with Gemini...")
                        q_progress.progress(80, text="80% — Generating answer with Gemini...")
                        chain = RetrievalQAWithSourcesChain.from_chain_type(
                            llm=llm,
                            chain_type="stuff",
                            retriever=vectorstore.as_retriever(search_kwargs={"k": TOP_K}),
                            chain_type_kwargs={"prompt": STRUCTURED_QA_PROMPT},
                        )
                        result = chain.invoke({"question": query})
                        q_progress.progress(100, text="100% — Answer ready!")
                        q_status.update(label="Answer generated", state="complete", expanded=False)

                        st.session_state.last_latency = time.perf_counter() - start_time
                        st.session_state.last_query = query.strip()
                        st.session_state.last_result = result
                        st.session_state.last_chunks = chunks_with_scores
                        st.rerun()
                    except Exception as exc:
                        q_progress.empty()
                        q_status.update(label="Query failed", state="error", expanded=True)
                        st.error(f"Query failed: {exc}")

        # Display tabbed results if a query has been run
        result = st.session_state.last_result
        chunks = st.session_state.last_chunks
        sources_list = parse_sources(result.get("sources", "")) if result else []

        tab_answer, tab_chunks, tab_sources, tab_debug = st.tabs([
            "Answer",
            f"Retrieved Chunks ({len(chunks)})",
            f"Sources ({len(sources_list)})",
            "Debug",
        ])

        with tab_answer:
            if result:
                parsed = parse_structured_answer(result.get("answer", ""))
                safe_headline = html.escape(parsed["headline"])
                safe_summary = html.escape(parsed["summary"]).replace("\n", "<br>")
                src_count = len(sources_list)

                takeaways_html = ""
                if parsed["takeaways"]:
                    items = "".join(f"<li>{html.escape(t)}</li>" for t in parsed["takeaways"])
                    takeaways_html = (
                        f'<div class="takeaways-card">'
                        f'<div class="takeaways-title">{ICONS["chart_bars"]} Key Takeaways</div>'
                        f'<ul class="takeaways-list">{items}</ul>'
                        f'</div>'
                    )

                summary_html = f'<p class="answer-summary">{safe_summary}</p>' if safe_summary else ""

                st.markdown(
                    f"""
                    <div class="answer-box">
                        <div class="card-header" style="margin-bottom: 0.65rem;">
                            <div class="card-title-wrap">{ICONS["gemini"]} AI Answer</div>
                            <span class="status-pill">{ICONS["check"]} Grounded by {src_count} source{"s" if src_count != 1 else ""}</span>
                        </div>
                        <p class="answer-headline">{safe_headline}</p>
                        {summary_html}
                        {takeaways_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if sources_list:
                    st.markdown(
                        f'<div class="card-title-wrap" style="font-size:0.95rem; margin-bottom:0.25rem;">{ICONS["link"]} Sources</div>',
                        unsafe_allow_html=True,
                    )
                    cards_html = []
                    for src in sources_list:
                        preview = fetch_article_preview(src)
                        domain = urlparse(src).netloc or "Source"
                        mono = html.escape(domain_monogram(domain))
                        safe_domain = html.escape(domain)
                        safe_src = html.escape(src, quote=True)
                        safe_title = html.escape(preview["title"])
                        cards_html.append(
                            f'<a class="source-card" href="{safe_src}" target="_blank">'
                            f'<div class="source-card-top">'
                            f'<div class="source-brand"><span class="source-monogram">{mono}</span><span class="source-domain">{safe_domain}</span></div>'
                            f'{ICONS["external"]}'
                            f'</div>'
                            f'<p class="source-url">{safe_title}</p></a>'
                        )
                    st.markdown(f'<div class="sources-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)
            else:
                st.info("Ask a question above to generate a source-backed answer from your indexed articles.")

        with tab_chunks:
            if chunks:
                for idx, (doc, score) in enumerate(chunks, start=1):
                    src = doc.metadata.get("source", "Unknown")
                    with st.expander(f"Chunk {idx} — L2 Distance: {score:.4f} ({urlparse(src).netloc or src})"):
                        st.write(doc.page_content)
                        st.caption(f"Source: {src}")
            else:
                st.caption("Run a question to inspect the exact top-k chunks retrieved by FAISS.")

        with tab_sources:
            if sources_list:
                for idx, src in enumerate(sources_list, start=1):
                    st.markdown(f"**{idx}. {urlparse(src).netloc or 'Article'}**  \n[{src}]({src})")
            else:
                st.caption("Cited source links for your question will appear here.")

        with tab_debug:
            if result:
                st.json({
                    "question": result.get("question"),
                    "answer": result.get("answer"),
                    "sources": sources_list,
                    "latency_seconds": round(st.session_state.last_latency, 3) if st.session_state.last_latency else None,
                    "top_k": TOP_K,
                    "llm_model": LLM_MODEL,
                    "embedding_model": EMBEDDING_MODEL,
                })
            else:
                st.caption("Debug telemetry and raw chain output will appear after your first query.")

# ================================ RIGHT COLUMN ===============================
with col_right:
    lat_text = f"{st.session_state.last_latency:.1f}s" if st.session_state.last_latency else "—"

    # Card 1: Visual 4-step Pipeline Status + mini metrics
    with st.container(border=True):
        queried = st.session_state.last_result is not None
        health_class = "status-pill" if index_ready else "status-pill status-pill-idle"
        health_label = "Healthy" if index_ready else "Idle"

        st.markdown(
            f'<div class="card-header">'
            f'<div class="card-title-wrap">{ICONS["layers"]} Pipeline Status</div>'
            f'<span class="{health_class}">{health_label}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        check_svg = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>'
        step_ing = ("step-done", check_svg) if index_ready else ("step-pending", "1")
        step_spl = ("step-done", check_svg) if index_ready else ("step-pending", "2")
        step_idx = ("step-done", check_svg) if index_ready else ("step-pending", "3")
        step_qry = ("step-done", check_svg) if queried else ("step-pending", "4")

        st.markdown(
            f"""
            <div class="stepper">
                <div class="step-item"><div class="step-dot {step_ing[0]}">{step_ing[1]}</div><div class="step-label">Ingest</div></div>
                <div class="step-item"><div class="step-dot {step_spl[0]}">{step_spl[1]}</div><div class="step-label">Split</div></div>
                <div class="step-item"><div class="step-dot {step_idx[0]}">{step_idx[1]}</div><div class="step-label">Index<br>(FAISS)</div></div>
                <div class="step-item"><div class="step-dot {step_qry[0]}">{step_qry[1]}</div><div class="step-label">Query</div></div>
            </div>
            <div class="mini-stats-row">
                <div class="mini-stat"><p class="mini-stat-val">{len(st.session_state.indexed_urls)}</p><p class="mini-stat-lbl">Articles</p></div>
                <div class="mini-stat"><p class="mini-stat-val">{st.session_state.chunk_count}</p><p class="mini-stat-lbl">Chunks</p></div>
                <div class="mini-stat"><p class="mini-stat-val">{lat_text}</p><p class="mini-stat-lbl">Response</p></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Card 2: Model & RAG Architecture Stack with Gemini Logos
    with st.container(border=True):
        st.markdown(
            f'<div class="card-header"><div class="card-title-wrap">{ICONS["cpu"]} Model Stack</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="stack-row"><span class="stack-key">LLM (Answer)</span><span class="stack-val">{ICONS["gemini"]} Gemini Flash-Lite</span></div>
            <div class="stack-row"><span class="stack-key">Embeddings</span><span class="stack-val">{ICONS["gemini"]} Gemini Embeddings</span></div>
            <div class="stack-row"><span class="stack-key">Vector DB</span><span class="stack-val">{ICONS["db"]} FAISS</span></div>
            <div class="stack-row"><span class="stack-key">Chain Type</span><span class="stack-val">{ICONS["link"]} Stuff Chain</span></div>
            <div class="stack-row"><span class="stack-key">Top-k</span><span class="stack-val">{ICONS["layers"]} k = {TOP_K}</span></div>
            <div class="stack-row"><span class="stack-key">Chunk Count</span><span class="stack-val">{ICONS["file"]} {st.session_state.chunk_count} chunks</span></div>
            <div class="stack-row"><span class="stack-key">Embedding Dim.</span><span class="stack-val">{ICONS["cpu"]} {EMBEDDING_DIM} dims</span></div>
            """,
            unsafe_allow_html=True,
        )

    # Card 3: Real-time System Overview Stats
    with st.container(border=True):
        st.markdown(
            f'<div class="card-header"><div class="card-title-wrap">{ICONS["info"]} System Overview</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="stats-grid">
                <div class="stat-tile stat-green">
                    {ICONS["file"]}
                    <p class="stat-num">{len(st.session_state.indexed_urls)}</p>
                    <p class="stat-label">Indexed</p>
                </div>
                <div class="stat-tile stat-indigo">
                    {ICONS["layers"]}
                    <p class="stat-num">{st.session_state.chunk_count}</p>
                    <p class="stat-label">Chunks</p>
                </div>
                <div class="stat-tile stat-slate">
                    {ICONS["db"]}
                    <p class="stat-num">{EMBEDDING_DIM}</p>
                    <p class="stat-label">Dim</p>
                </div>
                <div class="stat-tile stat-amber">
                    {ICONS["clock"]}
                    <p class="stat-num">{lat_text}</p>
                    <p class="stat-label">Latency</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
