import os
import time
from typing import List, Dict, Tuple
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
import numpy as np
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class AdvancedRAG:
    """
    Advanced RAG with:
    1. Hybrid Search (Semantic + BM25)
    2. Parent Document Retrieval
    3. Cross-Encoder Re-ranking
    """
    
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.llm = ChatGoogleGenerativeAI(
            model=os.getenv("MODEL_NAME"),
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0
        )
        self.vectorstore = None
        self.bm25 = None
        self.documents = []
        self.parent_docs = {}  # Maps child chunk ID to parent context
        
    def load_and_process_documents(self, file_path: str):
        """Load documents and create both small chunks and parent contexts"""
        print("📄 Loading documents...")
        loader = TextLoader(file_path)
        raw_docs = loader.load()
        
        # Create parent chunks (larger context windows)
        parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        parent_chunks = parent_splitter.split_documents(raw_docs)
        
        # Create child chunks (smaller for precise matching)
        child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=300,
            chunk_overlap=50
        )
        
        # Build parent-child mapping
        all_child_chunks = []
        for parent_idx, parent_chunk in enumerate(parent_chunks):
            child_chunks = child_splitter.split_documents([parent_chunk])
            for child in child_chunks:
                # Add metadata to link child to parent
                child.metadata['parent_id'] = parent_idx
                # Add chunk index for reliable lookup
                child.metadata['chunk_index'] = len(all_child_chunks)
                self.parent_docs[len(all_child_chunks)] = parent_chunk.page_content
                all_child_chunks.append(child)
        
        self.documents = all_child_chunks
        print(f"✅ Created {len(all_child_chunks)} child chunks from {len(parent_chunks)} parent chunks")
        
    def build_indices(self):
        """Build both vector index and BM25 index"""
        print("🔨 Building search indices...")
        
        # 1. Vector Store (Semantic Search)
        self.vectorstore = Chroma.from_documents(
            self.documents,
            self.embeddings
        )
        
        # 2. BM25 Index (Keyword Search)
        tokenized_docs = [doc.page_content.lower().split() for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_docs)
        
        print("✅ Indices built successfully")
        
    def hybrid_search(self, query: str, k: int = 5) -> List[Tuple[Document, float]]:
        """
        Combine semantic search (vector) and keyword search (BM25)
        using Reciprocal Rank Fusion (RRF)
        """
        print(f"\n🔍 Performing hybrid search for: '{query}'")
        
        # 1. Semantic Search
        semantic_results = self.vectorstore.similarity_search_with_score(query, k=k*2)
        
        # 2. BM25 Keyword Search
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_top_indices = np.argsort(bm25_scores)[::-1][:k*2]
        
        # 3. Reciprocal Rank Fusion
        rrf_scores = {}
        k_constant = 60  # RRF constant
        
        # Add semantic search scores
        for rank, (doc, score) in enumerate(semantic_results):
            # Use metadata index instead of list.index()
            doc_id = doc.metadata.get('chunk_index')
            if doc_id is not None:
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k_constant + rank + 1)
        
        # Add BM25 scores
        for rank, doc_idx in enumerate(bm25_top_indices):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0) + 1 / (k_constant + rank + 1)
        
        # Sort by combined score
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:k]
        
        print(f"   • Semantic search found {len(semantic_results)} results")
        print(f"   • BM25 search found {len(bm25_top_indices)} results")
        print(f"   • Hybrid fusion returned top {len(sorted_docs)} results")
        
        return [(self.documents[doc_id], score) for doc_id, score in sorted_docs]
    
    def rerank_with_cross_encoder(self, query: str, docs: List[Tuple[Document, float]]) -> List[Tuple[Document, float]]:
        """
        Simulate cross-encoder re-ranking
        In production, you'd use: sentence-transformers/ms-marco-MiniLM-L-6-v2
        For this demo, we'll use a simple relevance heuristic
        """
        print("🎯 Re-ranking with cross-encoder...")
        
        # Simple heuristic re-ranking based on query term overlap
        # In production, replace with actual cross-encoder model
        reranked = []
        query_terms = set(query.lower().split())
        
        for doc, score in docs:
            doc_terms = set(doc.page_content.lower().split())
            overlap = len(query_terms.intersection(doc_terms))
            # Boost score based on term overlap
            boosted_score = score * (1 + 0.1 * overlap)
            reranked.append((doc, boosted_score))
        
        reranked.sort(key=lambda x: x[1], reverse=True)
        print(f"   • Re-ranked {len(reranked)} documents")
        
        return reranked
    
    def get_parent_context(self, child_docs: List[Tuple[Document, float]]) -> str:
        """Retrieve parent document context for better LLM understanding"""
        print("📚 Retrieving parent contexts...")
        
        parent_contexts = []
        seen_parents = set()
        
        for doc, score in child_docs:
            # Use metadata index instead of list.index()
            doc_idx = doc.metadata.get('chunk_index')
            parent_id = doc.metadata.get('parent_id')
            
            if parent_id not in seen_parents and doc_idx is not None:
                parent_context = self.parent_docs.get(doc_idx, doc.page_content)
                parent_contexts.append(parent_context)
                seen_parents.add(parent_id)
        
        combined_context = "\n\n---\n\n".join(parent_contexts)
        print(f"   • Retrieved {len(parent_contexts)} unique parent contexts")
        
        return combined_context
    
    def generate_answer(self, query: str, context: str, max_retries: int = 3) -> str:
        """Generate answer with retry logic for rate limits"""
        
        prompt = f"""Based on the following context, answer the question accurately and concisely.
If the context doesn't contain enough information, say so.

Context:
{context}

Question: {query}

Answer:"""
        
        retry_delay = 5
        
        for attempt in range(max_retries):
            try:
                response = self.llm.invoke(prompt)
                return response.content
            except Exception as e:
                if "429" in str(e) or "rate" in str(e).lower():
                    if attempt < max_retries - 1:
                        wait_time = retry_delay * (2 ** attempt)
                        print(f"⚠️  Rate limit hit. Retrying in {wait_time} seconds... (Attempt {attempt + 1}/{max_retries})")
                        time.sleep(wait_time)
                    else:
                        print(f"❌ Error after {max_retries} attempts: {e}")
                        raise
                else:
                    raise
    
    def query(self, query: str, k: int = 3) -> Dict:
        """
        Main query method implementing the complete Advanced RAG pipeline
        """
        print("\n" + "="*60)
        print("🚀 ADVANCED RAG PIPELINE")
        print("="*60)
        
        # Step 1: Hybrid Search
        hybrid_results = self.hybrid_search(query, k=k)
        
        # Step 2: Cross-Encoder Re-ranking
        reranked_results = self.rerank_with_cross_encoder(query, hybrid_results)
        
        # Step 3: Parent Document Retrieval
        parent_context = self.get_parent_context(reranked_results[:k])
        
        # Step 4: Generate Answer
        print("\n💡 Generating answer...")
        answer = self.generate_answer(query, parent_context)
        
        print("\n" + "="*60)
        print("📊 RESULTS")
        print("="*60)
        print(f"Query: {query}")
        print(f"\nAnswer: {answer}")
        print("="*60)
        
        return {
            "query": query,
            "answer": answer,
            "retrieved_chunks": len(hybrid_results),
            "parent_contexts": len(reranked_results[:k])
        }


def run_new_rag(query: str):
    """Main function to run the Advanced RAG system"""
    print("\n" + "🌟"*30)
    print("ADVANCED RAG WITH HYBRID SEARCH & RE-RANKING")
    print("🌟"*30 + "\n")
    
    # Initialize
    rag = AdvancedRAG()
    
    # Load data
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample.txt")
    rag.load_and_process_documents(data_path)
    
    # Build indices
    rag.build_indices()
    
    # Query
    result = rag.query(query)
    
    return result['answer']


if __name__ == "__main__":
    # Example usage
    run_new_rag("What is the role of the Critic in Burden of Proof RAG?")
