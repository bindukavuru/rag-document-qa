"""
Document Processor
Loads PDF files and splits them into chunks for the AI to process.
"""

from pypdf import PdfReader
from typing import List


def load_pdf(file_path: str) -> str:
    """
    Reads a PDF file and returns all its text as one big string.
    """
    reader = PdfReader(file_path)
    full_text = ""
    
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            full_text += page_text + "\n"
    
    return full_text


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Splits a long text into smaller overlapping chunks.
    
    chunk_size: how many characters per chunk
    overlap: how many characters overlap between chunks (keeps context)
    """
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start += chunk_size - overlap
    
    # Remove any empty chunks
    chunks = [c for c in chunks if c]
    
    return chunks


def process_document(file_path: str) -> List[str]:
    """
    Main function: loads a PDF and returns a list of text chunks.
    """
    print(f"📄 Loading: {file_path}")
    text = load_pdf(file_path)
    
    print(f"✂️  Splitting into chunks...")
    chunks = chunk_text(text)
    
    print(f"✅ Created {len(chunks)} chunks")
    return chunks


# Quick test - only runs if you run this file directly
if __name__ == "__main__":
    print("Document processor module loaded successfully ✅")