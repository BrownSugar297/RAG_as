import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from src.config import llm, embeddings, CHROMA_PATH, DATA_PATH, COLLECTION_NAME

def load_document(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def split_text(text: str) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_text(text)
    docs = [Document(page_content=c.strip()) for c in chunks if c and c.strip()]
    return docs

def build_vectorstore(docs: list[Document]) -> Chroma:
    if len(docs) == 0:
        raise ValueError("No documents found!")
    # persist_directory creates the local folder
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=CHROMA_PATH,
        collection_name=COLLECTION_NAME,
    )
    return vectorstore

def get_vectorstore(force_rebuild: bool = False) -> Chroma:
    if os.path.exists(CHROMA_PATH) and not force_rebuild:
        return Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embeddings,
            collection_name=COLLECTION_NAME,
        )

    text = load_document(DATA_PATH)
    docs = split_text(text)
    return build_vectorstore(docs)

def run_rag(query: str, vectorstore: Chroma):
    results = vectorstore.similarity_search(query, k=3)
    contexts = [r.page_content for r in results if r.page_content]
    
    context_text = "\n\n".join(contexts)
    prompt = f"Use ONLY the context below.\n\nContext:\n{context_text}\n\nQuestion: {query}\n\nAnswer:"
    response = llm.invoke(prompt)
    return response.content, contexts