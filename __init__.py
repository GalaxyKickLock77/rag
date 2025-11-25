"""
Advanced RAG Package - "New" Implementation

This package implements an advanced RAG system with:
- Hybrid Search (Semantic + BM25)
- Parent Document Retrieval
- Cross-Encoder Re-ranking
"""

from .advanced_rag import AdvancedRAG, run_new_rag

__all__ = ['AdvancedRAG', 'run_new_rag']
__version__ = '1.0.0'
