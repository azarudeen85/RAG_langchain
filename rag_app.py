import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")



# Page config
st.set_page_config(page_title="Multi-PDF RAG", page_icon="📚", layout="wide")
st.title("📚 Multi-PDF Q&A with Source Citations")

# Validate API key from environment
if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY environment variable not found. Set it before running this app.")
    st.stop()

# Initialize session state variables
if "store" not in st.session_state:
    st.session_state.store = None
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

# Sidebar for document upload and indexing controls
with st.sidebar:
    st.header("1. Upload Documents")
    files = st.file_uploader(
        "Upload one or more PDFs",
        type="pdf",
        accept_multiple_files=True
    )

    chunk_size = st.slider("Chunk size (characters)", min_value=300, max_value=2000, value=1000, step=100)
    chunk_overlap = st.slider("Chunk overlap (characters)", min_value=0, max_value=400, value=150, step=50)
    top_k = st.slider("Chunks to retrieve (k)", min_value=2, max_value=10, value=5)

    if st.button("Build Vector Store", type="primary", disabled=not files):
        with st.spinner("Loading, chunking, and embedding PDFs..."):
            chunks = []
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )

            for f in files:
                # Write uploaded file to a temporary path for PyPDFLoader
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(f.getvalue())
                    tmp_path = tmp.name

                try:
                    loader = PyPDFLoader(tmp_path)
                    pages = loader.load()

                    # Replace temp path with original filename & convert page to 1-indexed
                    for page in pages:
                        page.metadata["source"] = f.name
                        page.metadata["page"] = page.metadata.get("page", 0) + 1

                    file_chunks = splitter.split_documents(pages)
                    chunks.extend(file_chunks)
                finally:
                    os.remove(tmp_path)

            if chunks:
                embeddings = OpenAIEmbeddings()
                st.session_state.store = FAISS.from_documents(chunks, embeddings)
                st.session_state.chunk_count = len(chunks)
                st.session_state.indexed_files = [f.name for f in files]
                st.success(f"Indexed {len(chunks)} chunks from {len(files)} PDF(s).")
            else:
                st.warning("No readable text found in the uploaded PDFs.")

    if st.session_state.store is not None:
        st.divider()
        st.caption(f"**Status:** {st.session_state.chunk_count} chunks indexed")
        st.caption("**Files:** " + ", ".join(st.session_state.indexed_files))

# Main Q&A area
st.header("2. Ask a Question Across All PDFs")
question = st.text_input("Enter your question:")

if question:
    if st.session_state.store is None:
        st.info("Please upload PDFs and click **Build Vector Store** in the sidebar first.")
    else:
        with st.spinner("Searching documents and generating answer..."):
            retriever = st.session_state.store.as_retriever(search_kwargs={"k": top_k})
            docs = retriever.invoke(question)

            # Build context with explicit source tags so the LLM can cite and compare them
            context_blocks = []
            for d in docs:
                source_name = d.metadata.get("source", "Unknown file")
                page_num = d.metadata.get("page", "?")
                context_blocks.append(f"\n{d.page_content}")

            context_text = "\n\n---\n\n".join(context_blocks)

            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    "You are a careful research assistant answering questions strictly from the provided document excerpts.\n"
                    "- Cite the exact file name and page number inline using [File Name, Page X].\n"
                    "- **Conflict detection:** If two or more sources disagree, state that clearly. Do NOT silently pick one. Present each source's claim side by side with its file name and page number.\n"
                    "- If the answer is not in the provided context, say you cannot find it in the uploaded documents."
                ),
                (
                    "human",
                    "Context:\n{context}\n\nQuestion: {question}"
                )
            ])

            llm = ChatOpenAI(model="gpt-4o-mini", openai_api_key=api_key)
            chain = prompt | llm
            response = chain.invoke({"context": context_text, "question": question})

            st.subheader("Answer")
            st.markdown(response.content)

            st.subheader("Retrieved Sources")
            for i, d in enumerate(docs, start=1):
                source_name = d.metadata.get("source", "Unknown file")
                page_num = d.metadata.get("page", "?")
                with st.expander(f"{i}. {source_name} — Page {page_num}"):
                    st.write(d.page_content)
                    st.caption(f"Metadata: {source_name} | page {page_num}")
