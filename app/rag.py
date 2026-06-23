import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

CHROMA_PATH = "./chroma_db"

from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(
    model="embeddinggemma",
    base_url="http://localhost:11434"

)

def build_vectorstore():
    loader = PyPDFLoader("hr_policy.pdf")
    pages = loader.load()
    print(f"Loaded {len(pages)} pages")

    splitter = TokenTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )
    chunks = splitter.split_documents(pages)
    print(f"Split into {len(chunks)} chunks")

    print("Building knowledge base chunk by chunk...")
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )
    
    for i, chunk in enumerate(chunks):
        vectorstore.add_documents([chunk])
        if i % 100 == 0:
            print(f"Processed {i}/{len(chunks)} chunks...")

    print("Done! Knowledge base created successfully.")
    return vectorstore

def load_vectorstore():
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )
    print("Loaded existing knowledge base.")
    return vectorstore

def get_vectorstore():
    if os.path.exists(CHROMA_PATH):
        return load_vectorstore()
    else:
        return build_vectorstore()

if __name__ == "__main__":
    vectorstore = get_vectorstore()
    
    query = " How many days of annual leave do employees get? "
    results = vectorstore.similarity_search(query, k=3)
    
    print("\n--- Search Results ---")
    for i, doc in enumerate(results):
        print(f"\nResult {i+1}:")
        print(doc.page_content)