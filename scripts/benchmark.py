import os
import sys
import time
import json
import statistics

# Add project root to sys path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.api.rag_pipeline import run_text_rag

TEST_QUERIES = [
    "What is the refund policy for premium users?",
    "How many days of paid time off do I get?",
    "What is the budget for home office equipment?",
    "Do I need a manager approval for sick leave?",
    "How long can I be absent before needing a doctor's note?",
    "Tell me about the technical equipment.",
    "Can I get a refund after 40 days?",
    "Where is HH Goa 2026?",
    "What is the leave policy?",
    "Who is eligible for standard issue laptop?"
]

def calculate_percentile(data, percentile):
    if not data:
        return 0
    data.sort()
    k = (len(data) - 1) * (percentile / 100.0)
    f = int(k)
    c = min(f + 1, len(data) - 1)
    if f == c:
        return data[int(k)]
    return data[f] + (data[c] - data[f]) * (k - f)

def run_benchmark(num_runs=5):
    print(f"Running benchmark with {len(TEST_QUERIES)} queries, each {num_runs} times...")
    results = {
        "stt_latencies": [],
        "retrieval_latencies": [],
        "generation_latencies": [],
        "total_latencies": []
    }
    
    # Warm up
    _ = run_text_rag(TEST_QUERIES[0])
    
    for query in TEST_QUERIES:
        for _ in range(num_runs):
            res = run_text_rag(query)
            lat = res["latency"]
            results["stt_latencies"].append(lat["stt_ms"])
            results["retrieval_latencies"].append(lat["retrieval_ms"])
            results["generation_latencies"].append(lat["generation_ms"])
            results["total_latencies"].append(lat["total_ms"])
            
    print("\n=== Benchmark Results ===")
    print(f"Total Queries Evaluated: {len(TEST_QUERIES) * num_runs}")
    
    metrics = {}
    for key, values in results.items():
        if key == "stt_latencies":
            continue # Text queries skip STT
            
        p50 = calculate_percentile(values, 50)
        p70 = calculate_percentile(values, 70)
        p100 = calculate_percentile(values, 100)
        mean = statistics.mean(values) if values else 0
        
        metrics[key] = {
            "p50": round(p50, 2),
            "p70": round(p70, 2),
            "p100": round(p100, 2),
            "mean": round(mean, 2)
        }
        
        print(f"\n{key.replace('_', ' ').title()}:")
        print(f"  P50:  {metrics[key]['p50']} ms")
        print(f"  P70:  {metrics[key]['p70']} ms")
        print(f"  P100: {metrics[key]['p100']} ms")
        print(f"  Mean: {metrics[key]['mean']} ms")
        
    os.makedirs("benchmark_results", exist_ok=True)
    with open("benchmark_results/baseline.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nSaved results to benchmark_results/baseline.json")

if __name__ == "__main__":
    run_benchmark(num_runs=5)
