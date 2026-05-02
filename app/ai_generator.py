"""
AI Generator
Uses Ollama (local AI) to generate answers based on retrieved chunks.
"""

import ollama
from typing import List


def generate_answer(question: str, context_chunks: List[str], model: str = "llama3.2") -> str:
    """
    Takes a user question and relevant document chunks, returns an AI-generated answer.
    """
    
    # Combine all chunks into one context string
    context = "\n\n".join([f"[Chunk {i+1}]\n{chunk}" for i, chunk in enumerate(context_chunks)])
    
    # Build the prompt - this is what we tell the AI
    prompt = f"""You are a helpful assistant that answers questions based on provided document excerpts.

GUIDELINES:
- Base your answer on the context provided below.
- For summary or overview questions, synthesize across all the context chunks to give a coherent summary.
- For specific factual questions, cite the relevant details from the context.
- If the question asks about something completely absent from the context, say "I don't have enough information to answer that based on the document."
- Be clear, helpful, and natural. Don't refuse to answer just because you only see excerpts — work with what you have.

CONTEXT FROM DOCUMENT:
{context}

QUESTION: {question}

ANSWER:"""
    
    # Send to Ollama
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    
    return response['message']['content']


# Quick test
if __name__ == "__main__":
    test_chunks = [
        "Bindu has 5+ years of experience as a backend engineer.",
        "She specializes in Go, Python, and GCP cloud platforms.",
        "Recently worked on AI-native pipelines at Apiezy."
    ]
    
    test_question = "What technologies does Bindu work with?"
    
    print("🤖 Generating answer...")
    answer = generate_answer(test_question, test_chunks)
    print(f"\nQuestion: {test_question}")
    print(f"\nAnswer: {answer}")