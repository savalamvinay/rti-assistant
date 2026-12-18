import os
from pathlib import Path
import re
from typing import List, Optional

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sentence_transformers import CrossEncoder
import streamlit as st


# ==================================================
# 1. PAGE CONFIGURATION & PATHS
# ==================================================

st.set_page_config(
    page_title="Indian RTI Act AI Assistant",
    page_icon="📜",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Auto-detect whether RTI_qdrant.db is placed inside Data/ or project root
if (BASE_DIR / "Data" / "RTI_qdrant.db").exists():
    QDRANT_PATH = BASE_DIR / "Data" / "RTI_qdrant.db"
else:
    QDRANT_PATH = BASE_DIR / "RTI_qdrant.db"

IMAGE_PATH = BASE_DIR / "assets" / "rti_banner.png"
COLLECTION_NAME = "rti_hybrid"


# ==================================================
# 2. CUSTOM CSS (MATCHING CRIMINAL_APP.PY)
# ==================================================

st.markdown(
    """
<style>
.main-title {
    text-align: center;
    color: #17336f;
    font-size: 35px;
    font-weight: 800;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 16px;
    margin-bottom: 25px;
}

.law-card {
    background-color: #f1f5f9;
    padding: 18px;
    border-radius: 12px;
    text-align: center;
    border: 1px solid #dbeafe;
    min-height: 125px;
}

.law-icon {
    font-size: 30px;
}

.law-title {
    color: #17336f;
    font-size: 16px;
    font-weight: 700;
    margin-top: 8px;
}

.law-sub {
    color: #475569;
    font-size: 13px;
    margin-top: 4px;
}

.mapping-box {
    background-color: #eff6ff;
    border-left: 4px solid #1d4ed8;
    padding: 12px 16px;
    border-radius: 6px;
    margin-bottom: 12px;
    font-size: 14px;
}

.stButton > button {
    border-radius: 10px;
    font-weight: 600;
}
</style>
""",
    unsafe_allow_html=True,
)


# ==================================================
# 3. HEADER AND BANNER
# ==================================================

if IMAGE_PATH.exists():
    st.image(str(IMAGE_PATH), use_container_width=True)
else:
    st.markdown(
        '<div class="main-title">📜 Indian Right to Information (RTI) AI Assistant</div>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="subtitle">'
    "Grounded Advanced Hybrid RAG Assistant for the Right to Information Act, 2005 (Act No. 22 of 2005) "
    "& Right to Information Rules, 2012"
    "</div>",
    unsafe_allow_html=True,
)


# ==================================================
# 4. SESSION STATE
# ==================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


def clear_chat():
    st.session_state.messages = []
    st.session_state.pending_question = None


# ==================================================
# 5. SIDEBAR CONFIGURATION
# ==================================================

with st.sidebar:
    st.header("⚙️ Assistant Settings")

    st.subheader("🔑 Gemini Configuration")
    gemini_key = os.getenv("GEMINI_API_KEY", "")

    if gemini_key:
        st.success("✅ Gemini API Key Loaded")
    else:
        gemini_key = st.text_input("Enter Gemini API Key", type="password")

    if gemini_key:
        os.environ["GEMINI_API_KEY"] = gemini_key
        os.environ["GOOGLE_API_KEY"] = gemini_key

    st.divider()

    st.subheader("🔍 Advanced Retrieval Settings")

    act_filter_option = st.selectbox(
        "Metadata Filter (Act / Rules)",
        options=[
            "Auto-detect",
            "All Documents",
            "Right to Information Act, 2005",
            "Right to Information Rules, 2012",
        ],
        index=0,
        help="Auto-detect filters by Act or Rules when explicitly mentioned in your question.",
    )

    use_query_rewriting = st.checkbox(
        "Enable Query Rewriting",
        value=True,
        help="Rewrites queries into standalone keyword-rich legal search queries using Gemini.",
    )

    fetch_k = st.slider(
        "Hybrid Candidates (fetch_k)",
        min_value=10,
        max_value=40,
        value=20,
        step=2,
        help="Number of initial candidates fetched via Dense + BM25 Hybrid search (RRF).",
    )

    rerank_top_n = st.slider(
        "Cross-Encoder Rerank Top-N",
        min_value=5,
        max_value=20,
        value=10,
        help="Number of top candidates kept after Cross-Encoder reranking.",
    )

    final_k = st.slider(
        "Final Chunks after MMR (k)",
        min_value=2,
        max_value=10,
        value=5,
        help="Final diverse chunks passed to Gemini after Maximal Marginal Relevance.",
    )

    lambda_mult = st.slider(
        "MMR Diversity (lambda_mult)",
        min_value=0.1,
        max_value=1.0,
        value=0.6,
        step=0.05,
        help="Higher values favor relevance; lower values favor diversity.",
    )

    show_sources = st.checkbox(
        "Show pipeline debug, quick-notes & sources",
        value=True,
    )

    st.divider()

    st.subheader("💬 Chat Management")
    st.button(
        "🗑️ Clear Chat History",
        on_click=clear_chat,
        use_container_width=True,
    )

    st.divider()
    st.caption(
        "Powered by all-MiniLM-L6-v2 + Qdrant/bm25 | ms-marco Cross-Encoder | MMR | Gemini 3.5 Flash-Lite"
    )


if not gemini_key:
    st.warning("Please add GEMINI_API_KEY to your .env file or enter it in the sidebar.")
    st.stop()


# ==================================================
# 6. DETERMINISTIC RTI SECTION & RULE INDEX
# ==================================================

RTI_SECTION_REFERENCE = {
    "Section 2(f)": ("RTI Act, 2005", "Definition of 'Information' (records, memos, e-mails, electronic data, private body info accessible by public authority)"),
    "Section 2(h)": ("RTI Act, 2005", "Definition of 'Public Authority' (constitutional, statutory, government-owned/controlled/substantially financed bodies & NGOs)"),
    "Section 2(j)": ("RTI Act, 2005", "Definition of 'Right to Information' (inspection of work/records, certified copies, samples, electronic printouts)"),
    "Section 3": ("RTI Act, 2005", "Right to Information (granted to all citizens)"),
    "Section 4": ("RTI Act, 2005", "Obligations of Public Authorities (suo motu proactive disclosure within 120 days & annual updates)"),
    "Section 5": ("RTI Act, 2005", "Designation of PIOs & APIOs (+5 days added when filed via APIO)"),
    "Section 6": ("RTI Act, 2005", "Request for Obtaining Information (in writing/electronic mode; no reason required; 5-day transfer rule under Sec 6(3))"),
    "Section 7": ("RTI Act, 2005", "Disposal of Request (30-day standard limit; 48 hours for life or liberty; free if delayed beyond deadline)"),
    "Section 8": ("RTI Act, 2005", "Exemption from Disclosure of Information (national security, trade secrets, fiduciary info, investigation, personal info under Sec 8(1)(j))"),
    "Section 9": ("RTI Act, 2005", "Grounds for Rejection (infringement of copyright subsisting in a person other than the State)"),
    "Section 10": ("RTI Act, 2005", "Severability (partial disclosure of non-exempt parts of a record)"),
    "Section 11": ("RTI Act, 2005", "Third Party Information (5-day notice to third party, 10 days for representation, 40-day total disposal limit)"),
    "Section 18": ("RTI Act, 2005", "Powers and Functions of Information Commissions (direct complaints & civil court inquiry powers)"),
    "Section 19": ("RTI Act, 2005", "Appeal (First Appeal within 30 days; Second Appeal to CIC/SIC within 90 days)"),
    "Section 20": ("RTI Act, 2005", "Penalties (₹250 per day up to ₹25,000 maximum + disciplinary action recommendation)"),
    "Section 22": ("RTI Act, 2005", "Act to Have Overriding Effect (overrides Official Secrets Act, 1923 and inconsistent laws)"),
    "Section 24": ("RTI Act, 2005", "Act Not to Apply to Certain Organisations (Second Schedule intelligence/security agencies, except corruption & human rights allegations — 45 days)"),
    "Rule 3": ("RTI Rules, 2012", "Application Fee (₹10 fee; ordinarily not exceeding 500 words excluding annexures)"),
    "Rule 4": ("RTI Rules, 2012", "Fees for Providing Information (₹2/page A-3/A-4; first hour of inspection free, ₹5/subsequent hour; ₹50/diskette)"),
    "Rule 5": ("RTI Rules, 2012", "Exemption from Payment of Fee (Below Poverty Line / BPL applicants with valid certificate)"),
    "Rule 6": ("RTI Rules, 2012", "Mode of Payment of Fee (cash against receipt, DD/banker's cheque/IPO, or electronic means)"),
    "Rule 8": ("RTI Rules, 2012", "Appeal to the Commission (mandatory verified documents list for Second Appeal to CIC)"),
}


# ==================================================
# 7. LOAD QDRANT HYBRID VECTOR STORE & RERANKER
# ==================================================

@st.cache_resource(
    show_spinner="Loading all-MiniLM-L6-v2, Qdrant/bm25, Cross-Encoder Reranker & RTI_qdrant.db..."
)
def load_retrieval_models():
    if not QDRANT_PATH.exists():
        raise FileNotFoundError(
            f"RTI_qdrant.db not found at: {QDRANT_PATH}. "
            "Extract RTI_qdrant.db.zip into the project root or Data/ folder."
        )

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True},
    )

    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")

    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    client = QdrantClient(path=str(QDRANT_PATH), read_only=True)

    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in collections:
        raise ValueError(
            f"Collection '{COLLECTION_NAME}' not found in {QDRANT_PATH}. "
            f"Available collections: {collections}"
        )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name="dense",
        sparse_vector_name="sparse",
    )

    return vector_store, client, embeddings, reranker


try:
    vector_store, qdrant_client, embeddings, reranker = load_retrieval_models()
    st.sidebar.success("✅ Hybrid Qdrant DB & Reranker Loaded")
except Exception as e:
    st.error(f"Initialization Error: {e}")
    st.stop()


# ==================================================
# 8. GEMINI MODEL & QUERY REWRITER
# ==================================================

@st.cache_resource
def load_llm_and_rewriter():
    llm_instance = init_chat_model("google_genai:gemini-3.5-flash-lite")

    rewrite_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a legal search query optimizer for the Indian RTI Act, 2005 and RTI Rules, 2012. "
            "Rewrite the user's question into a concise, standalone keyword-rich search query. "
            "Expand abbreviations (e.g., PIO -> Public Information Officer, BPL -> Below Poverty Line) "
            "and preserve any Section or Rule numbers. Output ONLY the rewritten query.",
        ),
        ("human", "{question}"),
    ])
    rewriter_chain = rewrite_prompt | llm_instance | StrOutputParser()
    return llm_instance, rewriter_chain


try:
    llm, rewrite_chain = load_llm_and_rewriter()
except Exception as e:
    st.error(f"Gemini Initialization Error: {e}")
    st.stop()


# ==================================================
# 9. ADVANCED RETRIEVAL PIPELINE
# ==================================================

def detect_rti_provisions(query: str) -> str:
    """Detects explicit Section or Rule numbers in the user's prompt for quick statutory context."""
    notes = []
    seen = set()

    for match in re.finditer(
        r"\b(?:Section|Sec\.?|s\.?)\s*(\d+)(?:\(([a-z0-9]+)\))?\b",
        query,
        flags=re.IGNORECASE,
    ):
        sec_num = match.group(1)
        sub = f"({match.group(2).lower()})" if match.group(2) else ""
        keys_to_check = [f"Section {sec_num}{sub}", f"Section {sec_num}"]
        for k in keys_to_check:
            if k in RTI_SECTION_REFERENCE and k not in seen:
                seen.add(k)
                act, desc = RTI_SECTION_REFERENCE[k]
                notes.append(f"- **{k}** ({act}): {desc}")

    for match in re.finditer(r"\bRule\s*(\d+)\b", query, flags=re.IGNORECASE):
        r_key = f"Rule {match.group(1)}"
        if r_key in RTI_SECTION_REFERENCE and r_key not in seen:
            seen.add(r_key)
            act, desc = RTI_SECTION_REFERENCE[r_key]
            notes.append(f"- **{r_key}** ({act}): {desc}")

    return "\n".join(notes)


def rewrite_query(question: str) -> str:
    try:
        rewritten = rewrite_chain.invoke({"question": question}).strip()
        return rewritten or question
    except Exception:
        return question


def build_metadata_filter(
    question: str, filter_mode: str = "Auto-detect"
) -> tuple[Optional[Filter], Optional[str]]:
    """Build a Qdrant Filter on metadata.act_name based on sidebar selection or auto-detection."""
    if filter_mode == "All Documents":
        return None, None

    if filter_mode in ("Right to Information Act, 2005", "Right to Information Rules, 2012"):
        act_name = "The " + filter_mode
    else:
        q_lower = question.lower()
        if "rules, 2012" in q_lower or "rti rules" in q_lower:
            act_name = "The Right to Information Rules, 2012"
        elif "act, 2005" in q_lower or "rti act" in q_lower:
            act_name = "The Right to Information Act, 2005"
        else:
            act_name = None

    if not act_name:
        return None, None

    return (
        Filter(
            must=[
                FieldCondition(
                    key="metadata.act_name",
                    match=MatchValue(value=act_name),
                )
            ]
        ),
        act_name,
    )


def rerank_docs(query: str, docs: List[Document], top_n: int = 10) -> List[Document]:
    if not docs:
        return []
    pairs = [(query, d.page_content) for d in docs]
    scores = reranker.predict(pairs)
    scored = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:top_n]]


def apply_mmr(
    query: str,
    docs: List[Document],
    k: int = 5,
    lambda_mult: float = 0.6,
) -> List[Document]:
    """Select k diverse yet relevant documents using normalized dense embeddings."""
    if len(docs) <= k:
        return docs

    q_vec = np.array(embeddings.embed_query(query), dtype=np.float32)
    d_vecs = np.array(embeddings.embed_documents([d.page_content for d in docs]), dtype=np.float32)

    # Embeddings are L2-normalized, so dot product == cosine similarity
    sim_to_query = d_vecs @ q_vec
    selected_indices: List[int] = [int(np.argmax(sim_to_query))]
    candidate_indices = [i for i in range(len(docs)) if i != selected_indices[0]]

    while len(selected_indices) < k and candidate_indices:
        best_idx = None
        best_score = -1e9
        for idx in candidate_indices:
            redundancy = max(float(d_vecs[idx] @ d_vecs[s]) for s in selected_indices)
            mmr_score = lambda_mult * float(sim_to_query[idx]) - (1.0 - lambda_mult) * redundancy
            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx
        selected_indices.append(best_idx)
        candidate_indices.remove(best_idx)

    return [docs[i] for i in selected_indices]


def advanced_retrieve(
    question: str,
    filter_mode: str = "Auto-detect",
    do_rewrite: bool = True,
    fetch_k_val: int = 20,
    rerank_n: int = 10,
    final_k_val: int = 5,
    lambda_val: float = 0.6,
) -> tuple[str, List[Document], dict]:
    provision_note = detect_rti_provisions(question)

    # 1. Query Rewriting
    rewritten_q = rewrite_query(question) if do_rewrite else question

    # 2. Metadata Filtering
    qdrant_filter, applied_act = build_metadata_filter(question, filter_mode=filter_mode)

    # 3. Hybrid RAG Search (Dense + BM25 + RRF)
    candidates = vector_store.similarity_search(
        query=rewritten_q,
        k=fetch_k_val,
        filter=qdrant_filter,
    )

    # 4. Cross-Encoder Reranking
    reranked = rerank_docs(rewritten_q, candidates, top_n=min(rerank_n, len(candidates)))

    # 5. Maximal Marginal Relevance (MMR)
    final_docs = apply_mmr(
        rewritten_q,
        reranked,
        k=min(final_k_val, len(reranked)),
        lambda_mult=lambda_val,
    )

    debug_info = {
        "rewritten_query": rewritten_q,
        "applied_filter": applied_act or "None (All Documents)",
        "hybrid_count": len(candidates),
        "rerank_count": len(reranked),
        "mmr_count": len(final_docs),
    }

    return provision_note, final_docs, debug_info


def format_docs(docs: List[Document]) -> str:
    formatted = []
    for idx, doc in enumerate(docs, start=1):
        meta = doc.metadata
        act_name = meta.get("act_name", "Right to Information Document")
        source_file = meta.get("source_file", "Unknown")
        formatted.append(
            f"[Chunk {idx} | Document: {act_name} | File: {source_file}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted)


# ==================================================
# 10. PROMPT TEMPLATE & GENERATION CHAIN
# ==================================================

prompt_template = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an expert legal assistant for the Indian Right to Information (RTI) Act, 2005
        and the Right to Information Rules, 2012.

        Answer the user's question strictly using ONLY the provided Statutory Reference Notes
        and Retrieved Context.

        STRICT CITATION RULES:
        1. Every legal rule, timeline, fee, exemption, or penalty MUST include an inline citation
           such as [RTI Act, 2005, Section 7(1)] or [RTI Rules, 2012, Rule 3].
        2. Highlight exact statutory timelines (e.g., 30 days, 48 hours, 5 days, 90 days) and exact
           rupee amounts (e.g., ₹10 application fee, ₹2 per page, ₹250/day up to ₹25,000 penalty)
           accurately when present in the context.
        3. End every response with a 'Sources Cited' bullet list naming the document(s) and
           Section/Rule numbers relied upon.
        4. If the answer is not present in the provided context, state:
           "I could not find that information in the provided RTI documents."
        5. Do not hallucinate or rely on outside assumptions. Use clear bullet points. This assistant
           provides general statutory information and is not a substitute for formal legal advice.
        """,
    ),
    (
        "human",
        """
        Detected Statutory Reference Notes:
        {provision_notes}

        Retrieved RTI Act & Rules Context:
        {context}

        User Question:
        {question}
        """,
    ),
])

answer_chain = prompt_template | llm | StrOutputParser()


# ==================================================
# 11. RTI FRAMEWORK OVERVIEW CARDS
# ==================================================

st.subheader("📚 Indian Right to Information Legal Framework")

cards = [
    (
        "🏛️",
        "RTI Act, 2005 (Act No. 22 of 2005)",
        "31 Sections & 2 Schedules • Citizen's Right to Access Public Authority Records",
    ),
    (
        "⏱️",
        "Strict Timelines & Fee Rules (2012)",
        "30-Day Reply • 48-Hr Life/Liberty • ₹10 Fee • Free for BPL & Delayed Replies",
    ),
    (
        "⚖️",
        "Appeals & PIO Penalties (Secs 19–20)",
        "30-Day First Appeal • 90-Day CIC/SIC Second Appeal • ₹250/Day Penalty (Max ₹25,000)",
    ),
]

columns = st.columns(3)
for col, (icon, title, subtitle) in zip(columns, cards):
    with col:
        st.markdown(
            f"""
            <div class="law-card">
                <div class="law-icon">{icon}</div>
                <div class="law-title">{title}</div>
                <div class="law-sub">{subtitle}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()


# ==================================================
# 12. APPLICATION TABS
# ==================================================

chat_tab, lookup_tab, about_tab = st.tabs([
    "💬 Ask RTI Assistant",
    "📑 Section & Rule Quick Lookup",
    "📖 About RTI Act & Rules",
])


# ==================================================
# 13. CHAT APPLICATION TAB
# ==================================================

with chat_tab:
    st.subheader("💬 Ask Your RTI Question")
    st.write(
        "Query filing procedures, fees, BPL exemptions, 30-day / 48-hour timelines, "
        "Section 8 exemptions, First/Second Appeals, or penalties against PIOs."
    )

    st.markdown("**⚡ Try these sample questions:**")

    sample_questions = [
        "Within how many days must a PIO respond to an RTI request, and what is the timeline if it concerns life or liberty?",
        "What is the application fee and word limit under RTI Rules, 2012, and who is exempted from paying fees?",
        "What happens if a Public Information Officer fails to reply within 30 days, and what penalty can the Commission impose under Section 20?",
        "What are the time limits and required documents for filing a First Appeal and a Second Appeal to the Central Information Commission?",
    ]

    sample_columns = st.columns(2)
    for index, question in enumerate(sample_questions):
        with sample_columns[index % 2]:
            if st.button(
                question,
                key=f"sample_{index}",
                use_container_width=True,
            ):
                st.session_state.pending_question = question
                st.rerun()

    st.divider()

    # Display previous messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    user_query = st.chat_input(
        "Ask about RTI Act 2005 sections, RTI Rules 2012, fees, timelines, exemptions, or appeals..."
    )

    if st.session_state.pending_question:
        user_query = st.session_state.pending_question
        st.session_state.pending_question = None

    if user_query:
        st.session_state.messages.append({
            "role": "user",
            "content": user_query,
        })

        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner(
                "🔎 Running Query Rewriting → Metadata Filter → Hybrid Search → Cross-Encoder Reranker → MMR..."
            ):
                try:
                    provision_note, retrieved_docs, debug_info = advanced_retrieve(
                        user_query,
                        filter_mode=act_filter_option,
                        do_rewrite=use_query_rewriting,
                        fetch_k_val=fetch_k,
                        rerank_n=rerank_top_n,
                        final_k_val=final_k,
                        lambda_val=lambda_mult,
                    )

                    if show_sources and provision_note:
                        st.markdown(
                            '<div class="mapping-box"><strong>📌 Matched Statutory Provisions:</strong>'
                            f"<br>{provision_note}</div>",
                            unsafe_allow_html=True,
                        )

                    if not retrieved_docs:
                        answer = "I could not find that information in the provided RTI documents."
                    else:
                        context = format_docs(retrieved_docs)
                        answer = answer_chain.invoke({
                            "provision_notes": provision_note or "None explicitly matched.",
                            "context": context,
                            "question": user_query,
                        })

                    st.markdown(answer)

                    if show_sources:
                        with st.expander("🛠️ Advanced RAG Pipeline Trace"):
                            st.markdown(
                                f"- **Rewritten Query:** `{debug_info['rewritten_query']}`\n"
                                f"- **Metadata Filter:** `{debug_info['applied_filter']}`\n"
                                f"- **Stage Flow:** Hybrid `{debug_info['hybrid_count']}` "
                                f"→ Reranker `{debug_info['rerank_count']}` "
                                f"→ MMR `{debug_info['mmr_count']}` final chunks"
                            )

                    if show_sources and retrieved_docs:
                        with st.expander(
                            f"🔍 View Final RTI Chunks ({len(retrieved_docs)} passages)"
                        ):
                            for index, doc in enumerate(retrieved_docs, start=1):
                                meta = doc.metadata
                                act = meta.get("act_name", "RTI Document")
                                src = meta.get("source_file", "Unknown")

                                st.markdown(f"**[{index}] {act}**")
                                st.caption(f"Source File: `{src}`")
                                st.write(
                                    doc.page_content[:900]
                                    + ("..." if len(doc.page_content) > 900 else "")
                                )
                                st.divider()

                except Exception as e:
                    answer = "Something went wrong while processing your question."
                    st.error(f"Error: {e}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
        })


# ==================================================
# 14. SECTION & RULE QUICK LOOKUP TAB
# ==================================================

with lookup_tab:
    st.subheader("📑 Instant RTI Section & Rule Lookup")
    st.write(
        "Browse key sections of the **RTI Act, 2005** and rules of the **RTI Rules, 2012**, "
        "or query the hybrid vector store directly for any section."
    )

    selected_item = st.selectbox(
        "Select a Section or Rule",
        options=list(RTI_SECTION_REFERENCE.keys()),
        format_func=lambda k: f"{k} ({RTI_SECTION_REFERENCE[k][0]}) — {RTI_SECTION_REFERENCE[k][1][:75]}...",
    )

    if selected_item:
        act_label, summary = RTI_SECTION_REFERENCE[selected_item]
        st.info(f"**{selected_item} — {act_label}**\n\n{summary}")

        if st.button(f"🔎 Retrieve Full Statutory Text for {selected_item}", use_container_width=False):
            with st.spinner(f"Fetching passages for {selected_item}..."):
                filter_target = (
                    "Right to Information Rules, 2012"
                    if "Rules" in act_label
                    else "Right to Information Act, 2005"
                )
                _, sec_docs, _ = advanced_retrieve(
                    f"Explain {selected_item} of {act_label} in detail",
                    filter_mode=filter_target,
                    do_rewrite=False,
                    fetch_k_val=15,
                    rerank_n=8,
                    final_k_val=3,
                    lambda_val=0.6,
                )
                for idx, d in enumerate(sec_docs, start=1):
                    st.markdown(f"**Passage {idx}** (`{d.metadata.get('source_file', 'Unknown')}`)")
                    st.write(d.page_content)
                    st.divider()


# ==================================================
# 15. ABOUT TAB
# ==================================================

with about_tab:
    st.subheader("Understanding the Right to Information Act, 2005 & Rules, 2012")

    rti_details = [
        (
            "📜 Core Citizen Rights (Sections 3, 4 & 6)",
            "Every Indian citizen has the legal right to inspect public works/documents, take certified "
            "copies or samples, and obtain electronic records. Applicants do not need to give any reason "
            "for seeking information (Section 6(2)).",
        ),
        (
            "⏱️ Mandatory Response Timelines (Sections 5, 6(3), 7 & 11)",
            "Standard requests must be answered within 30 days (+5 days if filed via an Assistant PIO "
            "or transferred to another department). Requests concerning life or liberty must be answered "
            "within 48 hours. Third-party information requests carry a 40-day limit.",
        ),
        (
            "💰 Application & Copying Fees (RTI Rules, 2012 — Rules 3 to 6)",
            "The standard application fee is ₹10 (ordinarily up to 500 words). Photocopies cost ₹2 per "
            "A-3/A-4 page, and the first hour of record inspection is free (₹5 per subsequent hour). "
            "BPL citizens are completely exempt, and information must be provided free of cost if the "
            "PIO misses the 30-day deadline (Section 7(6)).",
        ),
        (
            "⚖️ Exemptions, Appeals & Penalties (Sections 8, 19 & 20)",
            "Section 8 lists narrow exemptions (national security, trade secrets, fiduciary data, "
            "investigation interference, personal data), subject to a public interest override (Section 8(2)). "
            "Denied or unanswered requests can be challenged via a First Appeal (within 30 days) and a "
            "Second Appeal to the Information Commission (within 90 days), which can penalize errant "
            "PIOs ₹250/day up to ₹25,000.",
        ),
    ]

    for title, description in rti_details:
        with st.expander(title):
            st.write(description)

    st.info(
        "Architecture: Query Rewriting (Gemini 3.5 Flash-Lite) + Metadata Filtering (`metadata.act_name`) "
        "+ Hybrid Vector Retrieval (`all-MiniLM-L6-v2` Dense + `Qdrant/bm25` Sparse with RRF) "
        "+ Cross-Encoder Reranker (`ms-marco-MiniLM-L-6-v2`) + MMR Diversity + Deterministic Section/Rule Reference."
    )


# ==================================================
# 16. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        📜 Indian Right to Information (RTI) AI Assistant (Act 2005 & Rules 2012)
        <br>
        Built using Streamlit | LangChain | Qdrant Hybrid | Cross-Encoder Reranker | MMR | Gemini
    </div>
    """,
    unsafe_allow_html=True,
)
