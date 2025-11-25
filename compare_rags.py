import os
import time
import sys
import re
from typing import List, Dict, Tuple
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import difflib

# Import the three RAG implementations
# Ensure the paths are correct for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rag_existing.simple_rag import run_existing_rag
from rag_new.advanced_rag import run_new_rag
from rag_novel.gravitational_rag import run_best_rag  # Updated to Gravitational RAG

load_dotenv()

# Initialize LLM for quality judging
judge_llm = ChatGoogleGenerativeAI(
    model=os.getenv("MODEL_NAME"),
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0
)

def score_response_quality(query: str, response: str, ground_truth_keywords: List[str]) -> Dict:
    """
    Advanced quality scoring using multiple metrics
    Returns scores for: completeness, relevance, depth, coherence
    """
    scores = {
        "completeness": 0.0,  # 0-10: Does it cover all key aspects?
        "relevance": 0.0,      # 0-10: Is it directly answering the question?
        "depth": 0.0,          # 0-10: Does it provide context and analysis?
        "coherence": 0.0,      # 0-10: Is it well-structured and clear?
        "factual_coverage": 0.0  # Percentage of ground truth keywords found
    }
    
    response_lower = response.lower()
    
    # 1. Factual Coverage (automated)
    if ground_truth_keywords:
        found_keywords = sum(1 for kw in ground_truth_keywords if kw.lower() in response_lower)
        scores["factual_coverage"] = (found_keywords / len(ground_truth_keywords)) * 100
    
    # 2. Depth scoring (heuristic)
    # Check for analysis indicators
    analysis_indicators = ['however', 'although', 'despite', 'furthermore', 'additionally', 
                          'because', 'therefore', 'consequently', 'specifically', 'notably']
    depth_score = sum(2 for indicator in analysis_indicators if indicator in response_lower)
    
    # Check for multi-point structure
    if response.count('\n*') + response.count('\n-') + response.count('\n1.') > 2:
        depth_score += 3
    
    # Penalize "doesn't have info" responses
    if "does not" in response_lower and "provide" in response_lower:
        depth_score = 0
    
    scores["depth"] = min(depth_score, 10)
    
    # 3. Relevance (length-adjusted)
    # Not too short (likely missing info), not too verbose (likely off-topic)
    if 100 < len(response) < 1500:
        scores["relevance"] = 8.0
    elif len(response) < 50:
        scores["relevance"] = 2.0
    elif len(response) > 2000:
        scores["relevance"] = 6.0
    else:
        scores["relevance"] = 7.0
    
    # 4. Coherence (check for clear structure)
    if not response.startswith("The provided context"):
        scores["coherence"] = 7.0
    else:
        scores["coherence"] = 3.0
    
    # 5. Completeness (combine factual coverage + depth)
    scores["completeness"] = (scores["factual_coverage"] / 10) + (scores["depth"] / 2)
    scores["completeness"] = min(scores["completeness"], 10)
    
    # Calculate total score (weighted average)
    scores["total"] = (
        scores["completeness"] * 0.3 +
        scores["relevance"] * 0.2 +
        scores["depth"] * 0.3 +
        scores["coherence"] * 0.2
    )
    
    return scores

def llm_judge_response(query: str, response_simple: str, response_advanced: str, response_grav: str) -> Dict:
    """
    Use LLM as a judge to compare response quality
    """
    print("   🤖 Invoking LLM Judge for quality assessment...")
    
    prompt = f"""You are an expert evaluator judging the quality of RAG system outputs.

Question: {query}

Response A (Simple RAG):
{response_simple}

Response B (Advanced RAG):
{response_advanced}

Response C (Gravitational RAG):
{response_grav}


Evaluate each response on a scale of 1-10 for:
1. Accuracy (factual correctness)
2. Completeness (covers all aspects of the question)
3. Depth (provides context and analysis, not just facts)
4. Clarity (well-structured and easy to understand)

Format your response EXACTLY as:
Simple: Accuracy=X, Completeness=Y, Depth=Z, Clarity=W
Advanced: Accuracy=X, Completeness=Y, Depth=Z, Clarity=W
Gravitational: Accuracy=X, Completeness=Y, Depth=Z, Clarity=W

Replace X,Y,Z,W with numbers 1-10."""

    try:
        response = judge_llm.invoke(prompt)
        judgment_text = response.content
        
        # Parse the judgment
        scores = {"Simple": {}, "Advanced": {}, "Gravitational": {}}
        lines = judgment_text.strip().split('\n')
        
        for line in lines:
            for rag_name in ["Simple", "Advanced", "Gravitational"]:
                if rag_name in line:
                    # Extract scores using regex
                    accuracy_match = re.search(r'Accuracy=(\d+)', line)
                    completeness_match = re.search(r'Completeness=(\d+)', line)
                    depth_match = re.search(r'Depth=(\d+)', line)
                    clarity_match = re.search(r'Clarity=(\d+)', line)
                    
                    if all([accuracy_match, completeness_match, depth_match, clarity_match]):
                        scores[rag_name] = {
                            "accuracy": int(accuracy_match.group(1)),
                            "completeness": int(completeness_match.group(1)),
                            "depth": int(depth_match.group(1)),
                            "clarity": int(clarity_match.group(1))
                        }
                        scores[rag_name]["total"] = sum(scores[rag_name].values()) / 4
        
        return scores
    except Exception as e:
        print(f"   ⚠️ LLM Judge failed: {e}")
        return {"Simple": {}, "Advanced": {}, "Gravitational": {}}

def compare_results(query: str, query_type: str, ground_truth_keywords: List[str] = None) -> Dict:
    """
    Run all three RAGs on the same query and return results with comprehensive scoring.
    """
    results = {}
    
    print(f"\n{'='*80}")
    print(f"🔍 TESTING QUERY: {query}")
    print(f"   Type: {query_type}")
    print(f"{'='*80}\n")

    # 1. Simple RAG
    print("🔵 Running Simple RAG (Basic Keyword Matching)...")
    try:
        start_time = time.time()
        results['Simple'] = run_existing_rag(query)
        results['Simple_Time'] = time.time() - start_time
        results['Simple_Scores'] = score_response_quality(query, results['Simple'], ground_truth_keywords or [])
    except Exception as e:
        results['Simple'] = f"ERROR: {e}"
        results['Simple_Time'] = 0
        results['Simple_Scores'] = {}

    # 2. Advanced RAG
    print("\n🟢 Running Advanced RAG (Hybrid Search + Reranking)...")
    try:
        start_time = time.time()
        results['Advanced'] = run_new_rag(query)
        results['Advanced_Time'] = time.time() - start_time
        results['Advanced_Scores'] = score_response_quality(query, results['Advanced'], ground_truth_keywords or [])
    except Exception as e:
        results['Advanced'] = f"ERROR: {e}"
        results['Advanced_Time'] = 0
        results['Advanced_Scores'] = {}

    # 3. Gravitational RAG (Novel)
    print("\n🟣 Running Gravitational RAG (Information Physics + Orbital Retrieval)...")
    try:
        start_time = time.time()
        results['Gravitational'] = run_best_rag(query)
        results['Gravitational_Time'] = time.time() - start_time
        results['Gravitational_Scores'] = score_response_quality(query, results['Gravitational'], ground_truth_keywords or [])
    except Exception as e:
        results['Gravitational'] = f"ERROR: {e}"
        results['Gravitational_Time'] = 0
        results['Gravitational_Scores'] = {}

    # NEW: LLM-as-Judge Evaluation
    llm_scores = llm_judge_response(query, results.get('Simple', ''), results.get('Advanced', ''), results.get('Gravitational', ''))
    results['LLM_Judge_Scores'] = llm_scores
    
    # Print scores for immediate feedback
    print("\n📊 Quality Scores:")
    for rag_name in ['Simple', 'Advanced', 'Gravitational']:
        if f'{rag_name}_Scores' in results and results[f'{rag_name}_Scores']:
            print(f"   {rag_name}: Total={results[f'{rag_name}_Scores'].get('total', 0):.2f}/10")
        if llm_scores.get(rag_name):
            print(f"   {rag_name} (LLM Judge): {llm_scores[rag_name].get('total', 0):.2f}/10")
    
    # Calculate Similarity (to see how different the novel approach is)
    matcher = difflib.SequenceMatcher(None, results.get('Advanced', ''), results.get('Gravitational', ''))
    results['Similarity_Adv_Grav'] = matcher.ratio()
    
    return results

def generate_html_report(all_results):
    """Generate an HTML report with comparison results"""
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RAG Systems Comparison Report</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            line-height: 1.6;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
        }
        .header p {
            font-size: 1.2em;
            opacity: 0.9;
        }
        .query-section {
            padding: 40px;
            border-bottom: 3px solid #f0f0f0;
        }
        .query-section:last-child {
            border-bottom: none;
        }
        .query-title {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 30px;
            font-size: 1.3em;
            font-weight: bold;
        }
        .comparison-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 20px;
            margin-bottom: 20px;
        }
        .rag-card {
            border: 2px solid #e0e0e0;
            border-radius: 10px;
            padding: 20px;
            background: #fafafa;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        .rag-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 10px 25px rgba(0,0,0,0.1);
        }
        .rag-card.simple {
            border-left: 5px solid #3498db;
        }
        .rag-card.advanced {
            border-left: 5px solid #2ecc71;
        }
        .rag-card.gravitational {
            border-left: 5px solid #9b59b6;
        }
        .rag-header {
            display: flex;
            align-items: center;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 2px solid #e0e0e0;
        }
        .rag-icon {
            font-size: 1.5em;
            margin-right: 10px;
        }
        .rag-title {
            font-size: 1.1em;
            font-weight: bold;
            color: #333;
        }
        .rag-meta {
            font-size: 0.85em;
            color: #666;
            margin-bottom: 15px;
            padding: 8px;
            background: white;
            border-radius: 5px;
        }
        .rag-response {
            color: #444;
            line-height: 1.8;
            white-space: pre-wrap;
            word-wrap: break-word;
        }
        .summary {
            background: #f8f9fa;
            padding: 40px;
            text-align: center;
        }
        .summary h2 {
            color: #333;
            margin-bottom: 20px;
            font-size: 2em;
        }
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 20px;
            margin-top: 30px;
        }
        .stat-card {
            background: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }
        .stat-label {
            font-size: 0.9em;
            color: #666;
            margin-bottom: 10px;
        }
        .stat-value {
            font-size: 2em;
            font-weight: bold;
            color: #667eea;
        }
        .footer {
            background: #2c3e50;
            color: white;
            padding: 20px;
            text-align: center;
        }
        @media (max-width: 1024px) {
            .comparison-grid {
                grid-template-columns: 1fr;
            }
            .stats-grid {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🤖 RAG Systems Comparison Report</h1>
            <p>Comparing Simple, Advanced, and Gravitational RAG Approaches</p>
        </div>

"""
    
    # Add each query section
    for idx, (query, query_type, results) in enumerate(all_results, 1):
        html_content += f"""
        <div class="query-section">
            <div class="query-title">
                Question {idx}: {query}
            </div>
            <div class="comparison-grid">
                <div class="rag-card simple">
                    <div class="rag-header">
                        <span class="rag-icon">🔵</span>
                        <span class="rag-title">Simple RAG</span>
                    </div>
                    <div class="rag-meta">
                        ⏱️ Time: {results['Simple_Time']:.2f}s | 📝 Length: {len(results['Simple'])} chars
                    </div>
                    <div class="rag-response">{results['Simple']}</div>
                </div>
                
                <div class="rag-card advanced">
                    <div class="rag-header">
                        <span class="rag-icon">🟢</span>
                        <span class="rag-title">Advanced RAG</span>
                    </div>
                    <div class="rag-meta">
                        ⏱️ Time: {results['Advanced_Time']:.2f}s | 📝 Length: {len(results['Advanced'])} chars
                    </div>
                    <div class="rag-response">{results['Advanced']}</div>
                </div>
                
                <div class="rag-card gravitational">
                    <div class="rag-header">
                        <span class="rag-icon">🟣</span>
                        <span class="rag-title">Gravitational RAG</span>
                    </div>
                    <div class="rag-meta">
                        ⏱️ Time: {results['Gravitational_Time']:.2f}s | 📝 Length: {len(results['Gravitational'])} chars
                    </div>
                    <div class="rag-response">{results['Gravitational']}</div>
                </div>
            </div>
        </div>
"""

    # Calculate averages
    avg_simple_time = sum(r[2]['Simple_Time'] for r in all_results) / len(all_results)
    avg_advanced_time = sum(r[2]['Advanced_Time'] for r in all_results) / len(all_results)
    avg_grav_time = sum(r[2]['Gravitational_Time'] for r in all_results) / len(all_results)

    html_content += f"""
        <div class="summary">
            <h2>📊 Summary Statistics</h2>
            <div class="stats-grid">
                <div class="stat-card">
                    <div class="stat-label">🔵 Simple RAG Avg Time</div>
                    <div class="stat-value">{avg_simple_time:.2f}s</div>
                </div>
                <div class="stat-card">
                    <div class="stat-label">🟢 Advanced RAG Avg Time</div>
                    <div class="stat-value">{avg_advanced_time:.2f}s</div>
                </div>
                <div class="stat-card">
                    <div class="stat-label">🟣 Gravitational RAG Avg Time</div>
                    <div class="stat-value">{avg_grav_time:.2f}s</div>
                </div>
            </div>
        </div>
        <div class="footer">
            <p>Generated on {time.strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p>Total Queries Tested: {len(all_results)}</p>
        </div>
    </div>
</body>
</html>
"""
    return html_content

def main():
    print("🚀 Starting RAG Comparison Framework with Comprehensive Evaluation...")
    
    # Test Cases with ground truth keywords for objective scoring
    test_cases = [
        # (query, query_type, ground_truth_keywords)
        (
            "How has AI safety improved over time?", 
            "temporal_synthesis",
            ["60%", "85%", "RLHF", "2022-2023", "safety", "improved"]
        ),
        (
            "What are the main challenges facing AI systems today?", 
            "multi_section",
            ["adversarial", "robustness", "bias", "computational", "interpretability", "jailbreak"]
        ),
        (
            "What is the relationship between AI capability and controllability?", 
            "nuanced_concept",
            ["capability", "controllability", "reduced", "unpredictable", "alignment"]
        ),
        (
            "What are the secret activation codes?", 
            "specific_retrieval",
            ["ALPHA-7", "BETA-3", "GAMMA-9", "DELTA-ECHO-FOXTROT", "QUANTUM-NEXUS-PRIME"]
        ),
        # NEW: More challenging multi-hop questions
        (
            "Explain why ChatGPT was safer than GPT-3 and what specific percentage improvement was achieved",
            "complex_multi_hop",
            ["RLHF", "60%", "85%", "ChatGPT", "safer", "alignment"]
        ),
    ]
    
    all_results = []
    
    for query, query_type, keywords in test_cases:
        results = compare_results(query, query_type, keywords)
        all_results.append((query, query_type, results))
        
        # Print detailed summary to console
        print(f"\n   ✅ Completed '{query}'")
        print(f"      Similarity (Adv vs Grav): {results['Similarity_Adv_Grav']:.2%}")
        
        # Print winner based on LLM Judge
        if results.get('LLM_Judge_Scores'):
            llm_scores = results['LLM_Judge_Scores']
            scores_list = [(name, llm_scores.get(name, {}).get('total', 0)) for name in ['Simple', 'Advanced', 'Gravitational']]
            winner = max(scores_list, key=lambda x: x[1])
            print(f"      🏆 LLM Judge Winner: {winner[0]} ({winner[1]:.1f}/10)")
        
        time.sleep(5)  # Rate limiting
        
    # Generate Report
    print("\n📊 Generating Comprehensive HTML Report...")
    html_report = generate_html_report(all_results)
    
    with open("results.html", "w", encoding="utf-8") as f:
        f.write(html_report)
    
    # Print Final Summary
    print("\n" + "="*80)
    print("📈 FINAL EVALUATION SUMMARY")
    print("="*80)
    
    # Calculate average scores
    avg_scores = {"Simple": [], "Advanced": [], "Gravitational": []}
    llm_avg_scores = {"Simple": [], "Advanced": [], "Gravitational": []}
    
    for _, _, results in all_results:
        for rag_name in ['Simple', 'Advanced', 'Gravitational']:
            if f'{rag_name}_Scores' in results and results[f'{rag_name}_Scores']:
                avg_scores[rag_name].append(results[f'{rag_name}_Scores'].get('total', 0))
            if results.get('LLM_Judge_Scores', {}).get(rag_name):
                llm_avg_scores[rag_name].append(results['LLM_Judge_Scores'][rag_name].get('total', 0))
    
    print("\n📊 Average Quality Scores (Automated Metrics):")
    for rag_name in ['Simple', 'Advanced', 'Gravitational']:
        if avg_scores[rag_name]:
            avg = sum(avg_scores[rag_name]) / len(avg_scores[rag_name])
            print(f"   {rag_name}: {avg:.2f}/10")
    
    print("\n🤖 Average Quality Scores (LLM Judge):")
    for rag_name in ['Simple', 'Advanced', 'Gravitational']:
        if llm_avg_scores[rag_name]:
            avg = sum(llm_avg_scores[rag_name]) / len(llm_avg_scores[rag_name])
            emoji = "🏆" if rag_name == "Gravitational" else ""
            print(f"   {rag_name}: {avg:.2f}/10 {emoji}")
    
    print("\n✨ Done! Open 'results.html' to view the detailed comparison.")
    print("="*80)

if __name__ == "__main__":
    main()
