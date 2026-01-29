#!/usr/bin/env python3
"""
Quick test script to verify the WixQA RAG system works.
Run this after installing dependencies.
"""

print("Testing WixQA RAG System")
print("="*70)

try:
    print("\n1. Importing modules...")
    from rag_engine import WixQARAG
    print("   Imports successful")
    
    print("\n2. Initializing RAG system with WixQA dataset...")
    print("   Note: First run may take a minute to download embedding model")
    rag = WixQARAG(dataset_path=".")
    print(f"   Loaded {len(rag.qa_pairs)} QA pairs")
    print(f"   Created {len(rag.documents)} documents")
    print(f"   Indexed {len(rag.chunks)} chunks")
    
    print("\n3. Testing retrieval...")
    results = rag.retrieve("payment verification")
    print(f"   Retrieved {len(results)} documents")
    print(f"   Top result score: {results[0].score:.3f}")
    
    print("\n4. Testing query...")
    result = rag.query("Can I start accepting payments while my account is under verification?")
    print(f"   Generated answer: {result['answer'][:100]}...")
    print(f"   Confidence: {result['confidence_score']:.3f}")
    print(f"   Grounding: {result['grounding_score']:.3f}")
    print(f"   Citations: {len(result['citations'])}")
    
    print("\n" + "="*70)
    print("All tests passed - System is working correctly")
    print("\nDataset Info:")
    print(f"  Total QA pairs: {len(rag.qa_pairs)}")
    print(f"  Generation mode: Template-based")
    print(f"  Vector search: FAISS")
    print(f"  Embeddings: Sentence Transformers")
    print("\nNext steps:")
    print("  - Run 'python demo.py' for interactive demo")
    print("  - Run 'python api_server.py' to start the API")
    print("  - See FREE_LLM_OPTIONS.md for generation improvements")
    print("="*70)

except FileNotFoundError as e:
    print(f"\nDataset Error: {e}")
    print("\nRequired files in this directory:")
    print("  - test.jsonl (or test__1_.jsonl)")
    print("\nDownload from: https://huggingface.co/datasets/Wix/WixQA")
    print("="*70)
    
except Exception as e:
    print(f"\nError: {e}")
    print("\nTroubleshooting:")
    print("  1. Install dependencies: pip install -r requirements.txt")
    print("  2. Check internet connection (for model download)")
    print("  3. Update pip: pip install --upgrade pip")
    print("  4. Verify WixQA dataset files are present")
    print("="*70)
    raise