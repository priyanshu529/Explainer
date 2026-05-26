import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
import streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings

# Load API key from .env
load_dotenv()

# Streamlit UI
st.set_page_config(page_title="📘 Explainer", page_icon="📘", layout="centered")
st.title("📘 Doc Explainer")

uploaded_file = st.file_uploader("Upload a PDF or TXT file", type=["pdf", "txt"])

if uploaded_file:
    # Save uploaded file
    file_path = os.path.join("uploads", uploaded_file.name)
    os.makedirs("uploads", exist_ok=True)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Load & split document
    if file_path.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    else:
        loader = TextLoader(file_path, encoding="utf-8")

    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)
    docs = text_splitter.split_documents(documents)

    # Embeddings and Vector DB
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(docs, embedding=embeddings)
    retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 5, "fetch_k": 20})

    # Gemini LLM — picks up GOOGLE_API_KEY automatically from environment
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.5,
        google_api_key=st.secrets["GOOGLE_API_KEY"]
    )

    # Custom prompt
    prompt = PromptTemplate.from_template("""
    You are a careful AI assistant answering questions about a document.

    Use the provided context as the PRIMARY source of truth.

    Rules:
    - If the answer is clearly present in the context, answer using the context.
    - If the context is partially related, combine it carefully with general knowledge.
    - If the context does NOT contain enough information, say:
      "The document does not provide enough information about this."
    - Never invent details about the document.
    - Never claim the document mentioned something unless it appears in the context.
    - Keep answers concise and factual.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """)

    def format_docs(context):
        return "\n\n".join(doc.page_content for doc in context)

    chain = (
        RunnableParallel(
            context=retriever | RunnableLambda(format_docs),
            question=RunnablePassthrough(),
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    # Query input
    query = st.text_input("Ask a question:")

    if query:
        with st.spinner("Thinking..."):
            response = chain.invoke(query)
        st.markdown("**Result:**")
        st.write(response)
