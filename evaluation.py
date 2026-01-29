"""
Evaluation module for measuring WixQA RAG system quality.
Includes metrics for retrieval, generation, and end-to-end performance.
"""

import json
from typing import List, Dict, Any
from dataclasses import dataclass
import numpy as np
from rag_engine import WixQARAG


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics"""
    # Retrieval metrics
    retrieval_precision: float
    retrieval_recall: float
    retrieval_mrr: float  # Mean Reciprocal Rank
    
    # Generation metrics
    avg_confidence: float
    avg_grounding: float
    hallucination_rate: float
    
    # Overall
    total_queries: int
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "retrieval": {
                "precision": round(self.retrieval_precision, 3),
                "recall": round(self.retrieval_recall, 3),
                "mrr": round(self.retrieval_mrr, 3)
            },
            "generation": {
                "avg_confidence": round(self.avg_confidence, 3),
                "avg_grounding": round(self.avg_grounding, 3),
                "hallucination_rate": round(self.hallucination_rate, 3)
            },
            "total_queries": self.total_queries
        }


class WixQAEvaluator:
    """Evaluate WixQA RAG system performance"""
    
    def __init__(self, rag: WixQARAG):
        self.rag = rag
    
    def calculate_retrieval_metrics(
        self,
        question: str,
        ground_truth_answer: str
    ) -> Dict[str, float]:
        """
        Calculate retrieval metrics by checking if retrieved docs contain ground truth.
        
        Since WixQA doesn't always provide article IDs, we check if the retrieved
        documents contain similar content to the ground truth answer.
        """
        results = self.rag.retrieve(question)
        retrieved_texts = [r.document.content for r in results]
        
        # Check overlap with ground truth
        gt_words = set(ground_truth_answer.lower().split())
        overlaps = []
        
        for text in retrieved_texts:
            text_words = set(text.lower().split())
            overlap = len(gt_words.intersection(text_words)) / max(len(gt_words), 1)
            overlaps.append(overlap)
        
        # Metrics
        precision = max(overlaps) if overlaps else 0.0  # Best match
        recall = np.mean(overlaps) if overlaps else 0.0  # Average coverage
        
        # MRR: position of first good match (overlap > 0.3)
        mrr = 0.0
        for i, overlap in enumerate(overlaps, 1):
            if overlap > 0.3:
                mrr = 1.0 / i
                break
        
        return {
            "precision": precision,
            "recall": recall,
            "mrr": mrr
        }
    
    def evaluate_query(
        self,
        question: str,
        ground_truth_answer: str
    ) -> Dict[str, Any]:
        """
        Evaluate a single query against ground truth.
        
        Args:
            question: The question to evaluate
            ground_truth_answer: Expected answer from WixQA
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Calculate retrieval metrics
        retrieval_metrics = self.calculate_retrieval_metrics(question, ground_truth_answer)
        
        # Get full query result
        result = self.rag.query(question)
        
        # Check answer similarity with ground truth
        generated = result["answer"].lower()
        ground_truth = ground_truth_answer.lower()
        
        gen_words = set(generated.split())
        gt_words = set(ground_truth.split())
        
        answer_overlap = len(gen_words.intersection(gt_words)) / max(len(gt_words), 1)
        
        return {
            "question": question,
            "retrieval": retrieval_metrics,
            "generation": {
                "confidence": result["confidence_score"],
                "grounding": result["grounding_score"],
                "is_hallucinated": result["is_hallucinated"],
                "answer_similarity": answer_overlap
            },
            "generated_answer": result["answer"][:150] + "...",
            "ground_truth_preview": ground_truth_answer[:150] + "..."
        }
    
    def evaluate_batch(
        self,
        test_cases: List[Dict[str, Any]],
        max_samples: int = 50
    ) -> EvaluationMetrics:
        """
        Evaluate multiple queries from WixQA dataset.
        
        Args:
            test_cases: List of test cases from WixQA
            max_samples: Maximum number of samples to evaluate (for speed)
        
        Returns:
            EvaluationMetrics object
        """
        results = []
        
        print(f"Evaluating {min(len(test_cases), max_samples)} queries...")
        
        for i, test_case in enumerate(test_cases[:max_samples]):
            if i % 10 == 0:
                print(f"Progress: {i}/{min(len(test_cases), max_samples)}")
            
            result = self.evaluate_query(
                test_case["question"],
                test_case.get("answer", "")
            )
            results.append(result)
        
        # Aggregate metrics
        total = len(results)
        
        avg_precision = np.mean([r["retrieval"]["precision"] for r in results])
        avg_recall = np.mean([r["retrieval"]["recall"] for r in results])
        avg_mrr = np.mean([r["retrieval"]["mrr"] for r in results])
        
        avg_confidence = np.mean([r["generation"]["confidence"] for r in results])
        avg_grounding = np.mean([r["generation"]["grounding"] for r in results])
        hallucination_rate = sum(r["generation"]["is_hallucinated"] for r in results) / total
        
        return EvaluationMetrics(
            retrieval_precision=avg_precision,
            retrieval_recall=avg_recall,
            retrieval_mrr=avg_mrr,
            avg_confidence=avg_confidence,
            avg_grounding=avg_grounding,
            hallucination_rate=hallucination_rate,
            total_queries=total
        )


def run_evaluation():
    """Run full evaluation and print results"""
    print("WixQA RAG System Evaluation")
    print("="*70)
    
    # Initialize
    print("\nLoading WixQA dataset and RAG system...")
    rag = WixQARAG(dataset_path=".")
    evaluator = WixQAEvaluator(rag)
    
    print(f"Loaded {len(rag.qa_pairs)} QA pairs from WixQA")
    
    # Use actual WixQA test cases
    test_cases = rag.qa_pairs
    
    if not test_cases:
        print("\nError: No test cases found. Verify WixQA dataset is loaded.")
        return
    
    print(f"\nEvaluating on {min(len(test_cases), 50)} samples...")
    print("Note: Using first 50 for speed. Adjust max_samples for full evaluation.")
    
    # Show some sample evaluations
    print("\n" + "-"*70)
    print("Sample Query Results:")
    print("-"*70)
    
    for i, test_case in enumerate(test_cases[:5], 1):
        result = evaluator.evaluate_query(
            test_case["question"],
            test_case.get("answer", "")
        )
        
        print(f"\n{i}. {result['question'][:70]}...")
        print(f"   Retrieval - P: {result['retrieval']['precision']:.2f}, "
              f"R: {result['retrieval']['recall']:.2f}, "
              f"MRR: {result['retrieval']['mrr']:.2f}")
        print(f"   Generation - Conf: {result['generation']['confidence']:.2f}, "
              f"Ground: {result['generation']['grounding']:.2f}")
        print(f"   Answer Similarity: {result['generation']['answer_similarity']:.2f}")
    
    # Aggregate metrics
    print("\n" + "="*70)
    print("Running Full Evaluation")
    print("="*70 + "\n")
    
    metrics = evaluator.evaluate_batch(test_cases, max_samples=50)
    
    print("Retrieval Performance:")
    print(f"  Precision: {metrics.retrieval_precision:.3f}")
    print(f"  Recall: {metrics.retrieval_recall:.3f}")
    print(f"  MRR: {metrics.retrieval_mrr:.3f}")
    
    print("\nGeneration Performance:")
    print(f"  Avg Confidence: {metrics.avg_confidence:.3f}")
    print(f"  Avg Grounding: {metrics.avg_grounding:.3f}")
    print(f"  Hallucination Rate: {metrics.hallucination_rate:.1%}")
    
    print("\nInterpretation:")
    if metrics.retrieval_precision > 0.7:
        print("  - Good retrieval precision, finding relevant documents")
    else:
        print("  - Low retrieval precision, consider improving chunking strategy")
    
    if metrics.avg_grounding > 0.7:
        print("  - High grounding score, answers well-supported by context")
    else:
        print("  - Low grounding score, answers may lack support")
    
    if metrics.hallucination_rate < 0.2:
        print("  - Low hallucination rate, system is reliable")
    else:
        print("  - High hallucination rate, needs improvement")
    
    print("\n" + "="*70)
    
    # Save results
    results_file = "evaluation_results.json"
    with open(results_file, 'w') as f:
        json.dump(metrics.to_dict(), f, indent=2)
    
    print(f"\nResults saved to {results_file}")
    print("\nReference: WixQA paper at https://arxiv.org/abs/2505.08643")


if __name__ == "__main__":
    run_evaluation()