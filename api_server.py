from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import uvicorn
from rag_engine import WixQARAG
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="WixQA RAG API",
    description="Production RAG system for WixQA enterprise dataset",
    version="1.0.0"
)

# Initialize RAG system
print("Initializing RAG system...")
rag = WixQARAG(dataset_path=".")
print(f"Loaded {len(rag.qa_pairs)} QA pairs from WixQA dataset")


class QueryRequest(BaseModel):
    """Request schema for query endpoint"""
    question: str = Field(..., description="User question", min_length=3)
    top_k: Optional[int] = Field(None, description="Number of documents to retrieve", ge=1, le=10)


class Citation(BaseModel):
    """Citation schema with source information"""
    source_id: str
    relevance_score: float
    type: str
    excerpt: str
    article_ids: List[str] = []


class QueryResponse(BaseModel):
    """Response schema for query endpoint"""
    question: str
    answer: str
    citations: List[Citation]
    confidence_score: float
    grounding_score: float
    is_hallucinated: bool
    warning: Optional[str] = None


@app.get("/")
def root():
    """API information endpoint"""
    return {
        "service": "WixQA RAG API",
        "version": "1.0.0",
        "dataset": "WixQA Enterprise Benchmark",
        "qa_pairs_loaded": len(rag.qa_pairs),
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "query": "/query",
            "retrieve": "/retrieve",
            "stats": "/dataset/stats"
        }
    }


@app.get("/health")
def health_check():
    """System health check"""
    return {
        "status": "healthy",
        "qa_pairs_loaded": len(rag.qa_pairs),
        "documents_indexed": len(rag.documents),
        "chunks_indexed": len(rag.chunks),
        "generation_mode": "template-based"
    }


@app.post("/query", response_model=QueryResponse)
def query_endpoint(request: QueryRequest):
    """
    Query the RAG system with a question.
    
    Args:
        request: QueryRequest with question and optional top_k parameter
    
    Returns:
        QueryResponse with answer, citations, and quality metrics
    """
    try:
        if request.top_k:
            original_top_k = rag.top_k
            rag.top_k = request.top_k
        
        result = rag.query(question=request.question)
        
        if request.top_k:
            rag.top_k = original_top_k
        
        return QueryResponse(**result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/dataset/stats")
def dataset_stats():
    """Dataset statistics and sample questions"""
    return {
        "total_qa_pairs": len(rag.qa_pairs),
        "total_documents": len(rag.documents),
        "total_chunks": len(rag.chunks),
        "sample_questions": [qa['question'] for qa in rag.qa_pairs[:5]]
    }


@app.post("/retrieve")
def retrieve_endpoint(question: str, top_k: int = 5):
    """
    Retrieve relevant documents without answer generation.
    Useful for debugging retrieval quality.
    
    Args:
        question: Search query
        top_k: Number of results to return
    
    Returns:
        Retrieved documents with relevance scores
    """
    try:
        results = rag.retrieve(question, top_k)
        
        return {
            "question": question,
            "results": [
                {
                    "document_id": r.document.id,
                    "relevance_score": float(r.score),
                    "chunk_index": r.chunk_index,
                    "content": r.document.content[:300] + "...",
                    "metadata": r.document.metadata
                }
                for r in results
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sample-questions")
def sample_questions():
    """Get sample questions from dataset"""
    samples = []
    for qa in rag.qa_pairs[:10]:
        samples.append({
            "question": qa['question'],
            "has_answer": bool(qa.get('answer')),
            "num_article_refs": len(qa.get('article_ids', []))
        })
    return {"samples": samples, "total_available": len(rag.qa_pairs)}


if __name__ == "__main__":
    print("\n" + "="*70)
    print("Starting WixQA RAG API Server")
    print("="*70)
    print(f"QA pairs loaded: {len(rag.qa_pairs)}")
    print(f"Chunks indexed: {len(rag.chunks)}")
    print(f"Generation mode: Template-based (no API costs)")
    print("="*70)
    print("API documentation: http://localhost:8000/docs")
    print("Health check: http://localhost:8000/health")
    print("Dataset stats: http://localhost:8000/dataset/stats")
    print("="*70 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)