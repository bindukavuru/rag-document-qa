"""
NextWork RAG API
FastAPI application with endpoints for document upload and Q&A.
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import shutil
import os

from app.document_processor import process_document
from app.vector_store import (
    add_chunks_to_store,
    search_similar_chunks,
    get_total_documents,
    clear_all_documents
)
from app.ai_generator import generate_answer


# Create the FastAPI app
app = FastAPI(
    title="NextWork RAG API",
    description="An AI-powered document Q&A system using FastAPI, Ollama, and ChromaDB",
    version="1.0.0"
)

# Allow CORS so this can be called from any frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request models
class QuestionRequest(BaseModel):
    question: str
    top_k: int = 3


# Make sure uploads folder exists
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.get("/")
def root():
    """Welcome endpoint."""
    return {
        "message": "Welcome to NextWork RAG API 🚀",
        "endpoints": {
            "POST /upload": "Upload a PDF document",
            "POST /ask": "Ask a question about uploaded documents",
            "GET /status": "Check system status",
            "DELETE /reset": "Clear all documents"
        }
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF document. It will be chunked and stored for Q&A.
    """
    
    # Validate file type
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    # Save the uploaded file
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    
    try:
        # Process: extract text, chunk it
        chunks = process_document(file_path)
        
        if not chunks:
            raise HTTPException(status_code=400, detail="No text could be extracted from PDF")
        
        # Store in vector database
        chunks_stored = add_chunks_to_store(chunks, document_name=file.filename)
        
        return {
            "status": "success",
            "filename": file.filename,
            "chunks_created": chunks_stored,
            "message": f"Document processed and stored. You can now ask questions about it."
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")


@app.post("/ask")
async def ask_question(request: QuestionRequest):
    """
    Ask a question. The AI will answer based on uploaded documents.
    """
    
    # Check if any documents exist
    if get_total_documents() == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded yet. Please upload a PDF first."
        )
    
    try:
        # Step 1: Find relevant chunks
        relevant_chunks = search_similar_chunks(request.question, top_k=request.top_k)
        
        if not relevant_chunks:
            return {
                "question": request.question,
                "answer": "No relevant information found in uploaded documents.",
                "sources_used": 0
            }
        
        # Step 2: Generate AI answer
        answer = generate_answer(request.question, relevant_chunks)
        
        return {
            "question": request.question,
            "answer": answer,
            "sources_used": len(relevant_chunks),
            "context_chunks": relevant_chunks
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}")


@app.get("/status")
def get_status():
    """
    Check the system status and number of stored chunks.
    """
    return {
        "status": "running",
        "total_chunks_stored": get_total_documents(),
        "ai_model": "llama3.2 (local via Ollama)",
        "vector_store": "ChromaDB"
    }


@app.delete("/reset")
def reset_database():
    """
    Clear all stored documents. Useful for testing.
    """
    clear_all_documents()
    return {"status": "success", "message": "All documents cleared"}