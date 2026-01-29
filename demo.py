#!/usr/bin/env python3
"""
Interactive demo of the WixQA RAG system.
Run this to test the system without the API server.
"""

from rag_engine import WixQARAG
import json


def print_separator():
    print("\n" + "="*70 + "\n")


def print_result(result):
    """Display query result with metrics and citations"""
    print(f"Answer: {result['answer']}\n")
    print(f"Confidence Score: {result['confidence_score']:.3f}")
    print(f"Grounding Score: {result['grounding_score']:.3f}")
    print(f"Hallucination Risk: {'Yes' if result['is_hallucinated'] else 'No'}")
    
    if result['warning']:
        print(f"Warning: {result['warning']}")
    
    print(f"\nCitations ({len(result['citations'])}):")
    for i, citation in enumerate(result['citations'], 1):
        print(f"\n  [{i}] {citation['source_id']}")
        print(f"      Type: {citation['type']}")
        print(f"      Relevance: {citation['relevance_score']:.3f}")
        if citation.get('article_ids'):
            print(f"      Article IDs: {citation['article_ids'][:2]}...")
        print(f"      Excerpt: {citation['excerpt'][:100]}...")


def run_demo():
    """Run the interactive demo"""
    print("WixQA RAG System Demo")
    print_separator()
    
    print("Initializing RAG system with WixQA dataset...")
    print("Note: First run downloads the embedding model (~90MB)")
    
    try:
        rag = WixQARAG(dataset_path=".")
    except Exception as e:
        print(f"\nError loading dataset: {e}")
        print("\nRequired files in this directory:")
        print("  - test.jsonl or test__1_.jsonl")
        print("\nTroubleshooting:")
        print("  1. Verify dataset files exist")
        print("  2. Run: pip install -r requirements.txt")
        return
    
    print(f"Loaded {len(rag.qa_pairs)} QA pairs from WixQA")
    print(f"Indexed {len(rag.chunks)} chunks")
    print_separator()
    
    # Predefined test questions from WixQA
    test_questions = [
        "Can I start accepting payments while my account is under verification?",
        "How do I upgrade my email plan?",
        "Does Wix store work for selling services?",
        "How can I add discounts to service prices?",
        "How do I connect Google reviews to my website?",
        "How can I remove a gap on the mobile site?"
    ]
    
    print("Choose an option:")
    print("1. Run predefined test questions from WixQA")
    print("2. Enter custom questions")
    print("3. View dataset statistics")
    print("4. Exit")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == "1":
        print_separator()
        print("Running WixQA test questions\n")
        
        for i, question in enumerate(test_questions, 1):
            print(f"\n{'─'*70}")
            print(f"Question {i}/{len(test_questions)}: {question}")
            print('─'*70)
            
            result = rag.query(question)
            print_result(result)
            
            if i < len(test_questions):
                input("\nPress Enter for next question...")
    
    elif choice == "2":
        print_separator()
        print("Enter your questions (type 'quit' to exit)\n")
        
        while True:
            question = input("Question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                break
            
            if not question:
                continue
            
            print_separator()
            result = rag.query(question)
            print_result(result)
            print_separator()
    
    elif choice == "3":
        print_separator()
        print("WixQA Dataset Statistics\n")
        
        print(f"Total QA pairs: {len(rag.qa_pairs)}")
        print(f"Total documents: {len(rag.documents)}")
        print(f"Total chunks indexed: {len(rag.chunks)}")
        
        print(f"\nSample questions from dataset:")
        for i, qa in enumerate(rag.qa_pairs[:5], 1):
            print(f"\n{i}. {qa['question'][:80]}...")
            if qa.get('article_ids'):
                print(f"   Referenced articles: {len(qa['article_ids'])}")
    
    else:
        print("Exiting...")
        return
    
    print_separator()
    print("Demo completed")
    print("\nNext steps:")
    print("  - Run 'python api_server.py' to start the REST API")
    print("  - Run 'python evaluation.py' for quality metrics")
    print("  - See FREE_LLM_OPTIONS.md for generation improvements")


if __name__ == "__main__":
    run_demo()