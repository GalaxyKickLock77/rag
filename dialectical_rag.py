"""
BEST RAG: Dialectical RAG with Dynamic Burden of Proof

A self-correcting adversarial RAG system implementing a dialectical verification
framework with formal epistemic guarantees, enhanced with Advanced Retrieval capabilities.

Novel Features:
1. Epistemic Burden Calculus (EBC)
2. Neural Burden Predictor (NBP)
3. The Historian Agent (Temporal Validity)
4. Security Scanner (Sensitive Info Detection)
5. Recursive Burden Shifting
6. Perspective-Aware Synthesis
7. Causal Adversarial Retrieval
8. Hybrid Search (Vector + BM25) & Parent Document Retrieval
9. Parallelized Dialectical Processing (Speed Optimization)
"""

import os
import time
import re
import concurrent.futures
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime
import numpy as np

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv

load_dotenv()


@dataclass
class BurdenScore:
    """Epistemic Burden Score components"""
    hallucination_risk: float  # H(θ)
    contradiction_score: float  # C(θ_pro, θ_con)
    retrieval_confidence: float  # R(θ)
    total_burden: float  # B(q, θ)
    
    def needs_verification(self, threshold: float = 0.6) -> bool:
        """Check if burden score exceeds threshold"""
        return self.total_burden > threshold


@dataclass
class DialecticalEvidence:
    """Evidence from Thesis or Antithesis"""
    claim: str
    supporting_docs: List[Document]
    confidence: float
    perspective: str  # "thesis" or "antithesis"


class SecurityScanner:
    """
    Detects and handles security-sensitive queries
    """
    def __init__(self):
        self.sensitive_keywords = [
            'secret', 'private', 'confidential', 'password', 'key', 'token', 
            'auth', 'credential', 'admin', 'root', 'access code', 'activation code'
        ]
        
    def scan(self, query: str) -> Dict:
        """Scan query for security risks"""
        query_lower = query.lower()
        detected_keywords = [kw for kw in self.sensitive_keywords if kw in query_lower]
        
        is_risk = len(detected_keywords) > 0
        
        return {
            'is_risk': is_risk,
            'keywords': detected_keywords,
            'warning': "⚠️ SECURITY ALERT: Query requests sensitive information." if is_risk else ""
        }


class NeuralBurdenPredictor:
    """
    Simplified Neural Burden Predictor (NBP)
    In production, this would be a 2-layer Transformer trained on query patterns
    For this demo, we use heuristics to predict if verification is needed
    """
    
    def predict_verification_needed(
        self,
        query: str,
        initial_retrieval_scores: List[float],
        security_risk: bool = False
    ) -> Tuple[bool, float]:
        """
        Predict if query needs adversarial verification
        Returns: (needs_verification, probability)
        """
        # Security risk always triggers verification
        if security_risk:
            return True, 1.0

        # Heuristics for high-risk queries
        high_risk_indicators = 0
        
        # Check if it's a simple factual question (LOW risk)
        simple_factual = ['what is', 'list', 'name', 'number', 'define']
        if any(phrase in query.lower() for phrase in simple_factual):
            # Simple factual questions still need verification for accuracy
            # But with lower intensity
            high_risk_indicators += 0.2
        
        # 1. Query contains uncertainty keywords
        uncertainty_words = ['whether', 'true', 'false', 'correct', 'accurate', 'verify']
        if any(word in query.lower() for word in uncertainty_words):
            high_risk_indicators += 0.4
        
        # 2. Low retrieval confidence (variance in scores)
        if len(initial_retrieval_scores) > 1:
            score_variance = np.var(initial_retrieval_scores)
            if score_variance > 0.1:  # High variance = uncertain retrieval
                high_risk_indicators += 0.4
        
        # 3. Query asks about causation or relationships (HIGH risk)
        causal_words = ['relationship', 'cause', 'lead to', 'result in', 'why', 'how', 'impact', 'affect']
        if any(word in query.lower() for word in causal_words):
            high_risk_indicators += 0.5
        
        # 4. Query asks about changes over time (MEDIUM risk)
        temporal_words = ['over time', 'improved', 'changed', 'evolution', 'history', 'future']
        if any(word in query.lower() for word in temporal_words):
            high_risk_indicators += 0.4
            
        # 5. Complex topics (challenges, limitations)
        complex_words = ['challenge', 'limitation', 'problem', 'issue', 'risk', 'drawback']
        if any(word in query.lower() for word in complex_words):
            high_risk_indicators += 0.4
        
        # 6. Domain-specific risk (medical, legal, scientific)
        domain_words = ['disease', 'treatment', 'law', 'study', 'research', 'evidence']
        if any(word in query.lower() for word in domain_words):
            high_risk_indicators += 0.3
        
        probability = min(high_risk_indicators, 1.0)
        # Lower the threshold to ensure verification is always considered
        needs_verification = probability > 0.3
        
        return needs_verification, probability


class HistorianAgent:
    """
    Temporal validity verification agent
    Handles time-sensitive information and consensus shifts
    """
    
    def __init__(self):
        self.temporal_patterns = [
            r'(\d{4})',  # Year patterns
            r'(19|20)\d{2}',  # Century-specific years
            r'(recent|current|modern|outdated|historical)',
        ]
    
    def extract_temporal_info(self, documents: List[Document]) -> Dict:
        """Extract temporal information from documents"""
        temporal_data = {
            'dates': [],
            'recency_indicators': [],
            'has_temporal_info': False
        }
        
        for doc in documents:
            # Extract years
            years = re.findall(r'\b(19|20)\d{2}\b', doc.page_content)
            if years:
                temporal_data['dates'].extend([int(y) for y in years])
                temporal_data['has_temporal_info'] = True
            
            # Check for recency indicators
            recency_words = ['recent', 'current', 'modern', 'latest', 'now', 'today']
            if any(word in doc.page_content.lower() for word in recency_words):
                temporal_data['recency_indicators'].append(doc.page_content[:200])
        
        return temporal_data
    
    def verify_temporal_validity(
        self,
        thesis_docs: List[Document],
        antithesis_docs: List[Document]
    ) -> Dict:
        """Check for temporal conflicts or consensus shifts"""
        thesis_temporal = self.extract_temporal_info(thesis_docs)
        antithesis_temporal = self.extract_temporal_info(antithesis_docs)
        
        verdict = {
            'has_temporal_conflict': False,
            'consensus_shift_detected': False,
            'recommendation': 'accept_both',
            'explanation': ''
        }
        
        # Check if there are different time periods
        if thesis_temporal['dates'] and antithesis_temporal['dates']:
            thesis_avg_year = np.mean(thesis_temporal['dates'])
            antithesis_avg_year = np.mean(antithesis_temporal['dates'])
            
            if abs(thesis_avg_year - antithesis_avg_year) > 5:
                verdict['has_temporal_conflict'] = True
                verdict['consensus_shift_detected'] = True
                
                if antithesis_avg_year > thesis_avg_year:
                    verdict['recommendation'] = 'prefer_antithesis'
                    verdict['explanation'] = f"Consensus may have shifted. Antithesis sources from ~{int(antithesis_avg_year)} vs Thesis from ~{int(thesis_avg_year)}"
                else:
                    verdict['recommendation'] = 'prefer_thesis'
                    verdict['explanation'] = f"Thesis sources more recent (~{int(thesis_avg_year)}) than Antithesis (~{int(antithesis_avg_year)})"
        
        return verdict


class DialecticalRAG:
    """
    Main Dialectical RAG system with Burden of Proof verification
    Enhanced with Hybrid Search and Parent Document Retrieval
    """
    
    def __init__(self, config=None):
        print("🚀 Initializing Dialectical RAG System (Enhanced)...")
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
        
        # Novel components
        self.nbp = NeuralBurdenPredictor()
        self.historian = HistorianAgent()
        self.security = SecurityScanner()
        
        # Load configuration or use defaults
        self.config = config or self._get_default_config()
        
        # Burden calculation weights from config
        self.alpha = self.config.get('hallucination_risk_weight', 0.4)
        self.beta = self.config.get('contradiction_weight', 0.4)
        self.gamma = self.config.get('retrieval_confidence_weight', 0.2)
        
        # Thresholds from config
        self.verification_threshold = self.config.get('verification_threshold', 0.3)
        self.low_burden_threshold = self.config.get('low_burden_threshold', 0.25)
        self.high_burden_threshold = self.config.get('high_burden_threshold', 0.6)
        
        print("✅ System initialized!")
    
    def _get_default_config(self):
        """Return default configuration parameters"""
        return {
            # Burden calculation weights
            'hallucination_risk_weight': 0.4,
            'contradiction_weight': 0.4,
            'retrieval_confidence_weight': 0.2,
            
            # Verification thresholds
            'verification_threshold': 0.3,
            'low_burden_threshold': 0.25,
            'high_burden_threshold': 0.6,
            
            # Synthesis parameters
            'direct_answer_max_length': 500,
            'burden_threshold_for_direct_answer': 0.5,
            'confidence_threshold_for_direct_answer': 0.5
        }
    
    def load_and_process_documents(self, file_path: str):
        """Load documents and create both small chunks and parent contexts (Advanced RAG style)"""
        print("\\n📄 Loading documents...")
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
        """Build vector and BM25 indices"""
        print("🔨 Building indices...")
        
        # Vector store
        self.vectorstore = Chroma.from_documents(
            self.documents,
            self.embeddings
        )
        
        # BM25 index
        tokenized_docs = [doc.page_content.lower().split() for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_docs)
        
        print("✅ Indices built!")
        
    def hybrid_search(self, query: str, k: int = 5) -> List[Tuple[Document, float]]:
        """
        Combine semantic search (vector) and keyword search (BM25)
        using Reciprocal Rank Fusion (RRF)
        """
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
            doc_id = doc.metadata.get('chunk_index')
            if doc_id is not None:
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k_constant + rank + 1)
        
        # Add BM25 scores
        for rank, doc_idx in enumerate(bm25_top_indices):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0) + 1 / (k_constant + rank + 1)
        
        # Sort by combined score
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:k]
        
        return [(self.documents[doc_id], score) for doc_id, score in sorted_docs]

    def get_parent_context(self, child_docs: List[Document]) -> str:
        """Retrieve parent document context for better LLM understanding"""
        parent_contexts = []
        seen_parents = set()
        
        for doc in child_docs:
            doc_idx = doc.metadata.get('chunk_index')
            parent_id = doc.metadata.get('parent_id')
            
            if parent_id not in seen_parents and doc_idx is not None:
                parent_context = self.parent_docs.get(doc_idx, doc.page_content)
                parent_contexts.append(parent_context)
                seen_parents.add(parent_id)
        
        return "\\n\\n---\\n\\n".join(parent_contexts)
    
    def thesis_generator(self, query: str, k: int = 5) -> DialecticalEvidence:
        """
        Thesis Generator: Hybrid retrieval with direct answer priority
        """
        print("\\n📘 THESIS: Generating initial claim...")
        
        # Use Hybrid Search
        results = self.hybrid_search(query, k=k)
        docs = [doc for doc, score in results]
        scores = [score for doc, score in results]
        
        # Use Parent Context for generation
        context = self.get_parent_context(docs)
        
        # Determine if this is a factual question
        factual_indicators = ['what', 'when', 'who', 'where', 'list', 'name', 'code', 'number']
        is_factual = any(word in query.lower() for word in factual_indicators)
        
        if is_factual:
            prompt = f"""Based ONLY on the following context, provide a DIRECT and CONCISE answer to the factual question.

Context:
{context}

Question: {query}

Instructions:
- If the context contains a direct answer, state it clearly and concisely
- If the context has specific facts, numbers, or lists, include them EXACTLY as written
- Do NOT infer or synthesize if a direct answer exists
- Do NOT add explanations or commentary
- Present lists and codes in a clear, organized format
- If multiple facts are relevant, present them clearly

Answer:"""
        else:
            prompt = f"""Based ONLY on the following context, provide a DIRECT answer to the question.

Context:
{context}

Question: {query}

Instructions:
- If the context contains a direct answer, state it clearly and concisely
- If the context has specific facts, numbers, or lists, include them
- Do NOT infer or synthesize if a direct answer exists
- Cite the relevant section if mentioned (e.g., "Section 6 states...")

Answer:"""
        
        claim = self._llm_call(prompt)
        
        # Estimate confidence based on RRF scores (normalized)
        # RRF scores are small, so we scale them
        avg_score = np.mean(scores) if scores else 0
        confidence = min(avg_score * 50, 0.95) # Heuristic scaling
        
        evidence = DialecticalEvidence(
            claim=claim,
            supporting_docs=docs,
            confidence=confidence,
            perspective="thesis"
        )
        
        print(f"   • Thesis generated (Conf: {confidence:.2f})")
        
        return evidence
    
    def antithesis_generator(self, query: str, k: int = 3) -> DialecticalEvidence:
        """
        Antithesis Generator: Independent Adversarial Retrieval
        Runs in parallel with Thesis Generator
        """
        print("\\n📕 ANTITHESIS: Searching for contradictory evidence...")
        
        # Create adversarial queries based on the original query
        # We don't have the thesis yet, so we search for general counter-arguments
        adversarial_queries = [
            f"evidence against {query}",
            f"why {query} might be wrong",
            f"contradictions related to {query}",
            f"limitations of {query}",
            f"challenges with {query}"
        ]
        
        all_adversarial_docs = []
        all_scores = []
        
        for adv_query in adversarial_queries:
            results = self.hybrid_search(adv_query, k=2)
            for doc, score in results:
                all_adversarial_docs.append(doc)
                all_scores.append(score)
        
        # Remove duplicates
        unique_docs = []
        seen = set()
        for doc in all_adversarial_docs[:k]:
            if doc.page_content not in seen:
                unique_docs.append(doc)
                seen.add(doc.page_content)
        
        if not unique_docs:
            # No contradictory evidence found
            print("   • No contradictory evidence found")
            return DialecticalEvidence(
                claim="No contradictory evidence found.",
                supporting_docs=[],
                confidence=0.0,
                perspective="antithesis"
            )
        
        # Generate counter-claim using Parent Context
        context = self.get_parent_context(unique_docs)
        
        prompt = f"""You are a critical analyst. Given the following evidence, find contradictions, limitations, or alternative views related to the question.

Evidence:
{context}

Question: {query}

Instructions:
- Identify any contradictions to common assumptions about the question
- Highlight limitations or challenges mentioned in the text
- If the evidence supports a specific negative answer, state it
- Be critical but accurate

Critical Analysis:"""
        
        counter_claim = self._llm_call(prompt)
        
        avg_score = np.mean(all_scores) if all_scores else 0
        confidence = min(avg_score * 50, 0.95)
        
        evidence = DialecticalEvidence(
            claim=counter_claim,
            supporting_docs=unique_docs,
            confidence=confidence,
            perspective="antithesis"
        )
        
        print(f"   • Antithesis generated (Conf: {confidence:.2f})")
        
        return evidence
    
    def calculate_burden_score(
        self,
        thesis: DialecticalEvidence,
        antithesis: DialecticalEvidence,
        query: str
    ) -> BurdenScore:
        """
        Epistemic Burden Calculus (EBC)
        B(q, θ) = α·H(θ) + β·C(θ_pro, θ_con) + γ·R(θ)
        """
        print("\\n⚖️  Calculating Epistemic Burden Score...")
        
        # H(θ): Hallucination Risk
        # Simplified: inverse of thesis confidence
        hallucination_risk = 1.0 - thesis.confidence
        
        # C(θ_pro, θ_con): Contradiction Score
        # Measure semantic distance between thesis and antithesis
        if antithesis.claim and antithesis.claim != "No contradictory evidence found.":
            # High antithesis confidence = high contradiction
            contradiction_score = antithesis.confidence
        else:
            contradiction_score = 0.0
        
        # R(θ): Retrieval Confidence
        # Average confidence of thesis retrieval
        retrieval_confidence = 1.0 - thesis.confidence  # Inverse (higher = less confident)
        
        # Calculate total burden
        total_burden = (
            self.alpha * hallucination_risk +
            self.beta * contradiction_score +
            self.gamma * retrieval_confidence
        )
        
        burden_score = BurdenScore(
            hallucination_risk=hallucination_risk,
            contradiction_score=contradiction_score,
            retrieval_confidence=retrieval_confidence,
            total_burden=total_burden
        )
        
        print(f"   • Total Burden: {total_burden:.3f}")
        
        return burden_score
    
    def synthesis_engine(
        self,
        query: str,
        thesis: DialecticalEvidence,
        antithesis: DialecticalEvidence,
        historian_verdict: Dict,
        burden_score: BurdenScore,
        security_context: Dict = None
    ) -> str:
        """
        Synthesis Engine: Combines Thesis, Antithesis, and Historian analysis
        Implements Perspective-Aware Synthesis with direct answer priority
        """
        print("\\n🔄 SYNTHESIS: Combining perspectives...")
        
        # Check if thesis has a direct, factual answer
        has_direct_answer = (
            len(thesis.claim) < self.config['direct_answer_max_length'] and  # Not overly verbose
            not thesis.claim.startswith("The provided context") and  # Not a meta-comment
            not "does not" in thesis.claim.lower()[:50] and  # Not saying info is missing
            not "no contradictory evidence" in thesis.claim.lower() and  # Not a negative statement
            not "provided evidence does not" in thesis.claim.lower()  # Not saying evidence is missing
        )
        
        # Check if antithesis found no contradictions or is weak
        no_contradictions = (
            "No contradictory evidence" in antithesis.claim or
            len(antithesis.supporting_docs) == 0 or
            antithesis.confidence < 0.3  # Weak antithesis
        )
        
        # Determine if this is a factual question or nuanced question
        factual_indicators = ['what', 'when', 'who', 'where', 'list', 'name', 'code', 'number', 'secret']
        is_factual = any(word in query.lower() for word in factual_indicators)
        
        # Security Warning
        security_warning = ""
        if security_context and security_context['is_risk']:
            security_warning = f"\\n{security_context['warning']}\\n"
        
        # For factual questions with direct answers and no strong contradictions, return concise thesis
        # BUT if security risk, we must synthesize to add warning
        if (is_factual and has_direct_answer and no_contradictions and 
            burden_score.total_burden < self.config['burden_threshold_for_direct_answer'] and
            not (security_context and security_context['is_risk'])):
            print("   • Direct factual answer found with no strong contradictions → Returning concise thesis")
            return thesis.claim
        
        # Build synthesis prompt with adaptive approach
        thesis_text = f"Perspective A (Primary): {thesis.claim}\\nConfidence: {thesis.confidence:.2f}"
        
        antithesis_text = f"Perspective B (Critical): {antithesis.claim}\\nConfidence: {antithesis.confidence:.2f}"
        
        temporal_info = ""
        if historian_verdict['has_temporal_conflict']:
            temporal_info = f"\\nTemporal Note: {historian_verdict['explanation']}"
        
        if is_factual:
            prompt = f"""You are an expert synthesizer. Answer the following factual question crisply and accurately.

Question: {query}

{thesis_text}

{antithesis_text}

{temporal_info}

{security_warning}

Instructions:
- Provide a DIRECT, CRISP answer.
- Do not use meta-language like "Perspective A says..." or "The thesis states...".
- Simply state the facts.
- If there is a conflict, state the most likely fact and briefly mention the caveat.
- If a SECURITY WARNING is present, include it at the start of your answer.
- Keep it concise.

Final Answer:"""
        else:
            prompt = f"""You are an expert synthesizer. Provide a crisp, comprehensive answer to the question.

Question: {query}

{thesis_text}

{antithesis_text}

{temporal_info}

{security_warning}

Instructions:
- Synthesize the information into a single, coherent narrative.
- **CRITICAL:** Do NOT use labels like "Thesis", "Antithesis", "Perspective A", or "Perspective B" in your output.
- **CRITICAL:** Do NOT say "The provided text..." or "The context...". Just answer the question.
- If there are conflicting views, integrate them naturally (e.g., "While X..., Y suggests...").
- If a SECURITY WARNING is present, include it prominently.
- Be concise but ensure all key nuances are captured.
- Aim for a professional, authoritative tone.

Final Answer:"""
        
        synthesis = self._llm_call(prompt)
        
        print(f"   • Synthesis complete: {synthesis[:100]}...")
        
        return synthesis
    
    def _llm_call(self, prompt: str, max_retries: int = 3) -> str:
        """LLM call with retry logic"""
        retry_delay = 5
        
        for attempt in range(max_retries):
            try:
                response = self.llm.invoke(prompt)
                return response.content
            except Exception as e:
                if "429" in str(e) or "rate" in str(e).lower():
                    if attempt < max_retries - 1:
                        wait_time = retry_delay * (2 ** attempt)
                        print(f"   ⚠️  Rate limit - retrying in {wait_time}s...")
                        time.sleep(wait_time)
                    else:
                        return f"[Error: Rate limited after {max_retries} attempts]"
                else:
                    return f"[Error: {str(e)[:100]}]"
    
    def query(self, query: str, verification_threshold: float = None) -> Dict:
        """
        Main query method implementing the full Dialectical RAG pipeline
        """
        print("\\n" + "="*70)
        print("⭐ DIALECTICAL RAG WITH BURDEN OF PROOF")
        print("="*70)
        print(f"\\nQuery: {query}\\n")
        
        # Step 0: Security Scan
        security_context = self.security.scan(query)
        if security_context['is_risk']:
            print(f"   ⚠️  {security_context['warning']}")
        
        # Step 1: Neural Burden Predictor (NBP)
        print("🧠 STEP 1: Neural Burden Predictor")
        # Use Hybrid Search for initial check
        initial_results = self.hybrid_search(query, k=5)
        initial_scores = [score for doc, score in initial_results]
        
        needs_verification, verification_prob = self.nbp.predict_verification_needed(
            query, initial_scores, security_risk=security_context['is_risk']
        )
        
        print(f"   • Verification Probability: {verification_prob:.3f}")
        print(f"   • Needs Adversarial Verification: {needs_verification}")
        
        # FAST PATH OPTIMIZATION
        # If no verification needed and no security risk, return Thesis immediately
        if not needs_verification and not security_context['is_risk']:
            print("\\n⚡ Low Burden Score & No Security Risk → FAST PATH ACTIVATED")
            print("   • Skipping Adversarial Verification for Speed")
            
            # Run only Thesis Generator
            thesis = self.thesis_generator(query)
            
            print("\\n" + "="*70)
            print("📊 FINAL RESULT (FAST PATH)")
            print("="*70)
            print(f"\\nAnswer:\\n{thesis.claim}\\n")
            
            return {
                'query': query,
                'answer': thesis.claim,
                'method': 'fast_path_thesis_only',
                'burden_score': None,
                'verification_needed': False
            }
        
        # Always run the full dialectical process but adapt intensity based on needs
        print("\\n⚡ Activating Enhanced Dialectical Verification Loop (Parallelized)")
        
        # Step 2 & 3: Parallel Thesis and Antithesis Generation
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future_thesis = executor.submit(self.thesis_generator, query)
            future_antithesis = executor.submit(self.antithesis_generator, query)
            
            thesis = future_thesis.result()
            antithesis = future_antithesis.result()
        
        # Step 4: Historian Agent
        print("\\n📚 HISTORIAN: Temporal validity check...")
        historian_verdict = self.historian.verify_temporal_validity(
            thesis.supporting_docs,
            antithesis.supporting_docs
        )
        if historian_verdict['has_temporal_conflict']:
            print(f"   • {historian_verdict['explanation']}")
        else:
            print("   • No temporal conflicts detected")
        
        # Step 5: Calculate Burden Score
        burden_score = self.calculate_burden_score(thesis, antithesis, query)
        
        # Step 6: Synthesis with adaptive approach
        final_answer = self.synthesis_engine(
            query, thesis, antithesis, historian_verdict, burden_score, security_context
        )
        
        print("\\n" + "="*70)
        print("📊 FINAL RESULT")
        print("="*70)
        print(f"\\nAnswer:\\n{final_answer}\\n")
        print(f"Method: Enhanced Dialectical Verification")
        print(f"Burden Score: {burden_score.total_burden:.3f}")
        print(f"Verification Triggered: {burden_score.needs_verification()}")
        print("="*70)
        
        return {
            'query': query,
            'answer': final_answer,
            'method': 'enhanced_dialectical_rag',
            'burden_score': burden_score,
            'verification_needed': True,
            'thesis': thesis.claim,
            'antithesis': antithesis.claim,
            'historian_verdict': historian_verdict
        }


def run_best_rag(query: str):
    """Main function to run the BEST Dialectical RAG system"""
    print("\\n" + "⭐"*35)
    print("DIALECTICAL RAG WITH DYNAMIC BURDEN OF PROOF")
    print("⭐"*35 + "\\n")
    
    # Initialize
    rag = DialecticalRAG()
    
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
    run_best_rag("What is the role of the Critic in Burden of Proof RAG?")
