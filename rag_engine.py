import os
import json
import numpy as np
from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer
import faiss
from dataclasses import dataclass
import re


@dataclass
class Document:
    """Represents a document in the knowledge base"""
    id: str
    content: str
    metadata: Dict[str, Any]
    

@dataclass
class RetrievalResult:
    """Result from retrieval"""
    document: Document
    score: float
    chunk_index: int


class WixQARAG:
    """
    RAG system for WixQA dataset with semantic search, grounding, 
    citations, and hallucination detection.
    """
    
    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        top_k: int = 5,
        dataset_path: Optional[str] = None
    ):
        """
        Initialize the RAG system.
        
        Args:
            embedding_model: Name of sentence-transformer model
            chunk_size: Size of text chunks (in characters)
            chunk_overlap: Overlap between chunks
            top_k: Number of documents to retrieve
            dataset_path: Path to WixQA dataset JSONL files
        """
        self.embedding_model = SentenceTransformer(embedding_model)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.dataset_path = dataset_path or "."
        
        self.documents: List[Document] = []
        self.chunks: List[Dict] = []
        self.index: Optional[faiss.Index] = None
        self.qa_pairs: List[Dict] = []
        
        # Load WixQA data
        self._load_wixqa_data()
        self._build_index()
    
    def _load_wixqa_data(self):
        """Load WixQA dataset from JSONL files"""
        print("Loading WixQA dataset...")
        
        # Try to load QA pairs from test files
        qa_files = ["test.jsonl", "test__1_.jsonl"]
        
        for qa_file in qa_files:
            qa_path = os.path.join(self.dataset_path, qa_file)
            if os.path.exists(qa_path):
                print(f"Reading {qa_file}...")
                with open(qa_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            qa_pair = json.loads(line)
                            self.qa_pairs.append(qa_pair)
                            
                            # Create documents from QA pairs for the knowledge base
                            doc_id = f"qa_{len(self.documents)}"
                            
                            # Combine question and answer as the document content
                            content = f"Question: {qa_pair['question']}\n\nAnswer: {qa_pair['answer']}"
                            
                            doc = Document(
                                id=doc_id,
                                content=content,
                                metadata={
                                    "type": "qa_pair",
                                    "question": qa_pair['question'],
                                    "article_ids": qa_pair.get('article_ids', [])
                                }
                            )
                            self.documents.append(doc)
        
        print(f"Loaded {len(self.qa_pairs)} QA pairs")
        print(f"Created {len(self.documents)} documents")
    
    def _chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks"""
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + self.chunk_size
            chunk = text[start:end]
            
            # Try to break at sentence boundary
            if end < text_length:
                last_period = chunk.rfind('.')
                if last_period > self.chunk_size // 2:
                    chunk = chunk[:last_period + 1]
                    end = start + last_period + 1
            
            chunks.append(chunk.strip())
            start = end - self.chunk_overlap
            
            if start >= text_length:
                break
        
        return chunks
    
    def _build_index(self):
        """Build FAISS index from documents"""
        print("Building FAISS index...")
        all_chunks = []
        
        for doc in self.documents:
            chunks = self._chunk_text(doc.content)
            for i, chunk in enumerate(chunks):
                self.chunks.append({
                    "text": chunk,
                    "doc_id": doc.id,
                    "chunk_index": i,
                    "metadata": doc.metadata
                })
                all_chunks.append(chunk)
        
        # Generate embeddings
        print(f"Embedding {len(all_chunks)} chunks...")
        embeddings = self.embedding_model.encode(all_chunks, show_progress_bar=True)
        embeddings = np.array(embeddings).astype('float32')
        
        # Build FAISS index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        
        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        
        print(f"Indexed {len(self.chunks)} chunks")
    
    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievalResult]:
        """
        Retrieve most relevant document chunks for a query.
        
        Args:
            query: User question
            top_k: Number of results to return (defaults to self.top_k)
            
        Returns:
            List of RetrievalResult objects
        """
        if top_k is None:
            top_k = self.top_k
        
        # Encode query
        query_embedding = self.embedding_model.encode([query])
        query_embedding = np.array(query_embedding).astype('float32')
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding, top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            chunk_data = self.chunks[idx]
            doc = next(d for d in self.documents if d.id == chunk_data["doc_id"])
            
            results.append(RetrievalResult(
                document=doc,
                score=float(score),
                chunk_index=chunk_data["chunk_index"]
            ))
        
        return results
    
    def _calculate_grounding_score(self, answer: str, context: str) -> float:
        """
        Calculate how well the answer is grounded in the context.
        Uses phrase overlap between answer and context.
        """
        # Normalize text
        answer_lower = answer.lower()
        context_lower = context.lower()
        
        # Extract meaningful phrases (3+ words)
        answer_phrases = re.findall(r'\b\w+(?:\s+\w+){2,}\b', answer_lower)
        
        if not answer_phrases:
            return 0.5  # Neutral score for very short answers
        
        # Check how many phrases appear in context
        grounded_phrases = sum(1 for phrase in answer_phrases if phrase in context_lower)
        
        return min(grounded_phrases / len(answer_phrases), 1.0)
    
    def generate_answer_template(self, query: str, results: List[RetrievalResult]) -> str:
        """
        Generate answer using template-based extraction.
        No API calls required.
        """
        if not results:
            return "I don't have information about that in my knowledge base."
        
        # Get the top result
        top_result = results[0]
        
        # If the document has a direct answer (from QA pairs), use it
        if "question" in top_result.document.metadata:
            # Extract just the answer part
            content = top_result.document.content
            if "Answer: " in content:
                answer = content.split("Answer: ", 1)[1]
                return answer.strip()
        
        # Otherwise, extract relevant sentence
        query_lower = query.lower()
        content = top_result.document.content
        sentences = content.split('.')
        
        best_sentence = sentences[0]  # Default to first sentence
        max_overlap = 0
        
        query_words = set(query_lower.split())
        for sentence in sentences:
            sentence_words = set(sentence.lower().split())
            overlap = len(query_words.intersection(sentence_words))
            if overlap > max_overlap:
                max_overlap = overlap
                best_sentence = sentence
        
        return best_sentence.strip() + "."
    
    def generate_answer_chatgpt_style(self, query: str, results: List[RetrievalResult]) -> str:
        """
        Generate answer using a local LLM or simple extraction.
        
        Can be extended to support:
        - GPT4All (runs locally)
        - Ollama with llama2/mistral (runs locally)
        - Hugging Face Inference API (has free tier)
        """
        # Default to template-based extraction
        return self.generate_answer_template(query, results)
    
    def query(
        self,
        question: str,
        use_local_llm: bool = False
    ) -> Dict[str, Any]:
        """
        Main query method - retrieves context and generates grounded answer.
        
        Args:
            question: User question
            use_local_llm: Whether to use a local LLM (like Ollama)
            
        Returns:
            Dictionary with answer, citations, confidence score, and grounding score
        """
        # Retrieve relevant documents
        results = self.retrieve(question)
        
        # Generate answer
        if use_local_llm:
            answer = self.generate_answer_chatgpt_style(question, results)
        else:
            answer = self.generate_answer_template(question, results)
        
        # Calculate grounding score
        context = " ".join([r.document.content for r in results])
        grounding_score = self._calculate_grounding_score(answer, context)
        
        # Calculate confidence score (based on retrieval scores)
        confidence_score = float(np.mean([r.score for r in results])) if results else 0.0
        
        # Prepare citations
        citations = []
        seen_docs = set()
        for r in results[:3]:  # Top 3 citations
            if r.document.id not in seen_docs:
                seen_docs.add(r.document.id)
                citations.append({
                    "source_id": r.document.id,
                    "relevance_score": float(r.score),
                    "type": r.document.metadata.get("type", "unknown"),
                    "excerpt": r.document.content[:200] + "...",
                    "article_ids": r.document.metadata.get("article_ids", [])
                })
        
        # Detect potential hallucination
        is_hallucinated = grounding_score < 0.3
        
        return {
            "question": question,
            "answer": answer,
            "citations": citations,
            "confidence_score": round(confidence_score, 3),
            "grounding_score": round(grounding_score, 3),
            "is_hallucinated": is_hallucinated,
            "warning": "Low confidence - answer may not be fully supported by available information" if is_hallucinated else None
        }


# Example usage
if __name__ == "__main__":
    # Initialize with dataset path
    rag = WixQARAG(dataset_path=".")
    
    # Test queries
    test_questions = [
        "Can I start accepting payments while my account is under verification?",
        "How do I upgrade my email plan?",
        "Does Wix store work for selling services?",
        "How can I add discounts to service prices?"
    ]
    
    print("\n" + "="*70)
    print("Testing WixQA RAG System")
    print("="*70)
    
    for question in test_questions:
        print(f"\n{'─'*70}")
        print(f"Q: {question}")
        result = rag.query(question)
        print(f"A: {result['answer'][:200]}...")
        print(f"Confidence: {result['confidence_score']}")
        print(f"Grounding: {result['grounding_score']}")
        print(f"Citations: {len(result['citations'])} sources")