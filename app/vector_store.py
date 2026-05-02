"""
Vector Store
Handles storing and searching document chunks using ChromaDB.
"""

import chromadb
from chromadb.utils import embedding_functions
from typing import List


# Initialize ChromaDB - stores data in ./chroma_db folder on your computer
chroma_client = chromadb.PersistentClient(path="./chroma_db")

# Use a free, local embedding model (no API costs)
embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)


def get_or_create_collection(collection_name: str = "documents"):
    """
    Creates a 'collection' (like a folder) to store our document chunks.
    If it already exists, returns the existing one.
    """
    collection = chroma_client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_function
    )
    return collection


def add_chunks_to_store(chunks: List[str], document_name: str = "doc"):
    """
    Takes a list of text chunks and stores them in ChromaDB.
    Each chunk gets converted to a vector automatically.
    """
    collection = get_or_create_collection()
    
    # Generate unique IDs for each chunk
    ids = [f"{document_name}_chunk_{i}" for i in range(len(chunks))]
    
    # Add metadata so we know which document each chunk came from
    metadatas = [{"source": document_name, "chunk_index": i} for i in range(len(chunks))]
    
    collection.add(
        documents=chunks,
        ids=ids,
        metadatas=metadatas
    )
    
    print(f"✅ Stored {len(chunks)} chunks in vector database")
    return len(chunks)


def search_similar_chunks(query: str, top_k: int = 3) -> List[str]:
    """
    Takes a question and returns the most relevant chunks from stored documents.
    
    top_k: how many chunks to return (default 3 most relevant)
    """
    collection = get_or_create_collection()
    
    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )
    
    # Extract just the text chunks from the results
    relevant_chunks = results['documents'][0] if results['documents'] else []
    
    return relevant_chunks


def get_total_documents() -> int:
    """
    Returns how many chunks are currently stored.
    """
    collection = get_or_create_collection()
    return collection.count()


def clear_all_documents():
    """
    Wipes the entire vector store. Useful for testing.
    """
    try:
        chroma_client.delete_collection(name="documents")
        print("🗑️  Cleared all documents")
    except Exception as e:
        print(f"Nothing to clear: {e}")


# Quick test
if __name__ == "__main__":
    print("Testing vector store...")
    
    # Test storing some chunks
    test_chunks = [
        "Python is a popular programming language for AI development.",
        "FastAPI is a modern web framework for building APIs.",
        "Cooking pasta requires boiling water and adding salt."
    ]
    
    add_chunks_to_store(test_chunks, document_name="test")
    
    # Test searching
    print("\n🔍 Searching for: 'web development tools'")
    results = search_similar_chunks("web development tools", top_k=2)
    
    for i, chunk in enumerate(results, 1):
        print(f"\nResult {i}: {chunk}")
    
    print(f"\n📊 Total chunks in store: {get_total_documents()}")
    print("\n✅ Vector store working correctly!")