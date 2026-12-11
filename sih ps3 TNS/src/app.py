"""Streamlit chat interface for the local document Q&A assistant."""
import streamlit as st

from src.config import DOCUMENTS_DIR, OLLAMA_MODEL
from src.generate import answer_question
from src.ingest import build_index


st.set_page_config(page_title="Document Q&A Assistant", page_icon="✦", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --navy: #142238;
        --navy-deep: #0d192b;
        --gold: #c4a15b;
        --gold-pale: #e9d7ad;
        --ivory: #eee5d5;
        --paper: #f8f4ec;
        --ink: #202b39;
        --muted: #68717b;
    }
    html, body, [class*="css"] {
        font-family: "Aptos", "Segoe UI", sans-serif;
        color: var(--ink);
    }
    .stApp, [data-testid="stAppViewContainer"] {
        background: var(--ivory);
    }
    header[data-testid="stHeader"] {
        background: rgba(20, 34, 56, .98);
    }
    [data-testid="stToolbar"] { right: 1rem; }
    main .block-container {
        max-width: 1040px;
        padding: 2.2rem 2rem 7rem;
    }
    h1, h2, h3, .serif {
        font-family: "Cormorant Garamond", "Palatino Linotype", Georgia, serif !important;
        color: var(--navy) !important;
        letter-spacing: .025em;
    }
    .hero {
        position: relative;
        overflow: hidden;
        padding: 2.5rem 2.8rem 2.35rem;
        margin: .25rem 0 1.6rem;
        border: 1px solid rgba(196,161,91,.6);
        border-radius: 22px;
        color: var(--ivory);
        background: linear-gradient(125deg, var(--navy-deep) 0%, var(--navy) 72%, #20324a 100%);
        box-shadow: 0 16px 38px rgba(20,34,56,.13);
    }
    .hero:after {
        content: "";
        position: absolute;
        width: 230px; height: 230px;
        right: -62px; top: -94px;
        border: 1px solid rgba(196,161,91,.24);
        border-radius: 50%;
        box-shadow: 0 0 0 24px rgba(196,161,91,.045), 0 0 0 48px rgba(196,161,91,.035);
    }
    .hero-kicker {
        color: var(--gold-pale);
        text-transform: uppercase;
        letter-spacing: .25em;
        font-size: .72rem;
        margin-bottom: .9rem;
    }
    .hero h1 {
        color: var(--ivory) !important;
        font-size: clamp(2.25rem, 5vw, 3.35rem);
        line-height: 1.05;
        font-weight: 500;
        margin: 0 0 .85rem;
    }
    .hero-copy {
        max-width: 650px;
        color: #e2dfd7;
        font-size: 1.02rem;
        line-height: 1.65;
        margin: 0;
    }
    .hero-meta {
        display: flex;
        gap: .65rem;
        flex-wrap: wrap;
        margin-top: 1.45rem;
    }
    .hero-pill {
        border: 1px solid rgba(233,215,173,.35);
        border-radius: 99px;
        padding: .36rem .75rem;
        color: #f0e8d8;
        font-size: .78rem;
        background: rgba(255,255,255,.035);
    }
    .section-label {
        color: #746444;
        text-transform: uppercase;
        letter-spacing: .18em;
        font-size: .7rem;
        font-weight: 700;
        margin: .9rem 0 .65rem;
    }
    .welcome-card {
        border: 1px solid #dfd3bd;
        border-radius: 17px;
        background: rgba(248,244,236,.88);
        padding: 1.15rem 1.35rem;
        margin-bottom: .85rem;
    }
    .welcome-title {
        font-family: "Cormorant Garamond", "Palatino Linotype", Georgia, serif;
        font-size: 1.42rem;
        color: var(--navy);
        margin-bottom: .2rem;
    }
    .welcome-copy { color: var(--muted); line-height: 1.55; }
    .suggestion {
        height: 100%;
        border: 1px solid #ded2bc;
        border-radius: 14px;
        background: rgba(248,244,236,.72);
        padding: .85rem 1rem;
        color: #354150;
        font-size: .9rem;
        line-height: 1.45;
    }
    div[data-testid="stChatMessage"] {
        border: 1px solid #e1d7c7;
        border-radius: 17px;
        background: var(--paper);
        padding: .9rem 1rem;
        margin: .8rem 0;
        box-shadow: 0 4px 14px rgba(20,34,56,.035);
    }
    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: #e6dcc9;
        border-color: #d6c4a1;
    }
    [data-testid="stChatMessageAvatarAssistant"] { color: var(--gold) !important; }
    [data-testid="stChatInput"] {
        border: 1px solid #cdbb98;
        border-radius: 16px;
        background: var(--paper);
        box-shadow: 0 8px 22px rgba(20,34,56,.08);
    }
    [data-testid="stBottom"], [data-testid="stBottomBlockContainer"] {
        background: var(--ivory) !important;
        background-image: none !important;
    }
    [data-testid="stChatInput"] textarea {
        color: var(--ink) !important;
        background: var(--paper) !important;
    }
    [data-testid="stExpander"] {
        border: 1px solid #ddd1bd;
        border-radius: 13px;
        background: rgba(248,244,236,.7);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, var(--navy-deep), var(--navy));
        border-right: 1px solid rgba(196,161,91,.5);
    }
    [data-testid="stSidebar"] * { color: #eee7d9; }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: var(--ivory) !important;
    }
    .sidebar-brand {
        color: var(--gold-pale);
        font-family: "Cormorant Garamond", "Palatino Linotype", Georgia, serif;
        letter-spacing: .16em;
        font-size: 1.12rem;
        text-transform: uppercase;
        padding: .35rem 0 .8rem;
        border-bottom: 1px solid rgba(196,161,91,.4);
        margin-bottom: 1.15rem;
    }
    .sidebar-note {
        color: #c5cbd2;
        font-size: .85rem;
        line-height: 1.55;
        margin: .3rem 0 1rem;
    }
    .model-chip {
        color: var(--gold-pale) !important;
        background: rgba(7,17,31,.82) !important;
        border: 1px solid rgba(196,161,91,.4);
        border-radius: 11px;
        padding: .7rem .85rem;
        margin: .45rem 0 1rem;
        font-family: Consolas, "Courier New", monospace;
        font-size: .88rem;
    }
    .stButton > button {
        border: 1px solid var(--gold) !important;
        border-radius: 11px !important;
        color: var(--navy) !important;
        background: linear-gradient(135deg, #d7bd82, var(--gold)) !important;
        font-weight: 650 !important;
        transition: transform .15s ease, box-shadow .15s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(196,161,91,.25);
    }
    div[data-testid="stAlert"] { border-radius: 12px; }
    @media (max-width: 700px) {
        main .block-container { padding: 1rem 1rem 6rem; }
        .hero { padding: 1.65rem 1.4rem; border-radius: 17px; }
        .hero:after { right: -150px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

supported = {".pdf", ".txt", ".md"}
document_count = sum(1 for p in DOCUMENTS_DIR.rglob("*") if p.is_file() and p.suffix.lower() in supported)

with st.sidebar:
    st.markdown('<div class="sidebar-brand">✦ Document Atelier</div>', unsafe_allow_html=True)
    st.subheader("Your library")
    st.markdown(
        f'<div class="sidebar-note">{document_count} supported document(s) ready to search.<br>'
        'Add files to <code>data/documents</code>, then rebuild the index.</div>',
        unsafe_allow_html=True,
    )
    if st.button("Rebuild document index", use_container_width=True, icon="🔄"):
        with st.spinner("Reading documents and creating embeddings..."):
            try:
                count = build_index(reset=True)
                st.success(f"Library updated · {count} chunks indexed")
            except Exception as exc:
                st.error(str(exc))
    st.divider()
    st.caption("LOCAL LANGUAGE MODEL")
    st.markdown(
        f'<div style="background:#0D192B;color:#E9D7AD;border:1px solid rgba(196,161,91,.45);'
        f'border-radius:11px;padding:.7rem .85rem;margin:.45rem 0 1rem;'
        f'font-family:Consolas,\'Courier New\',monospace;font-size:.88rem">{OLLAMA_MODEL}</div>',
        unsafe_allow_html=True,
    )
    st.caption("Answers are generated from retrieved passages and include source references.")

st.markdown(
    f"""
    <section class="hero">
      <div class="hero-kicker">Depth · Trust · Clarity</div>
      <h1>Ask your knowledge base</h1>
      <p class="hero-copy">Find clear answers across your documents. Each response is grounded in retrieved passages, with sources you can inspect.</p>
      <div class="hero-meta">
        <span class="hero-pill">✦ {document_count} source documents</span>
        <span class="hero-pill">Local and private</span>
        <span class="hero-pill">Source-linked answers</span>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)


def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("View retrieved source passages"):
        for source in sources:
            meta = source["metadata"]
            st.markdown(
                f"**{meta['source']}** · page {meta['page']} · passage {meta['chunk']}"
            )
            st.write(source["text"])


if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown(
        """
        <div class="welcome-card">
          <div class="welcome-title">A considered answer starts with a good question.</div>
          <div class="welcome-copy">Ask about a policy, process, or detail in your library. If the documents do not say, the assistant will tell you.</div>
        </div>
        <div class="section-label">Try asking</div>
        """,
        unsafe_allow_html=True,
    )
    suggestions = st.columns(3)
    examples = [
        "What should I do if I get an MFA prompt I didn't start?",
        "How do I troubleshoot Campus-Secure Wi-Fi?",
        "What should I check before sharing a file?",
    ]
    for column, example in zip(suggestions, examples):
        with column:
            st.markdown(f'<div class="suggestion">“{example}”</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Conversation</div>', unsafe_allow_html=True)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources", []))

question = st.chat_input("Ask a question about your documents…")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your library…"):
                result = answer_question(question)
            st.markdown(result["answer"])
            show_sources(result["sources"])
            st.session_state.messages.append(
                {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
            )
        except Exception as exc:
            st.error(str(exc))
