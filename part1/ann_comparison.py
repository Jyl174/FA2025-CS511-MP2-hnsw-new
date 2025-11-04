import faiss
import numpy as np
import time
import matplotlib.pyplot as plt
from typing import List, Tuple

def fvecs_read(filename):
    """Read fvecs file format used by SIFT dataset"""
    return np.fromfile(filename, dtype=np.float32).reshape(-1, 128 + 1)[:, 1:]

def ivecs_read(filename):
    """Read ivecs file format used by SIFT dataset for ground truth"""
    return np.fromfile(filename, dtype=np.int32).reshape(-1, 100 + 1)[:, 1:]

def calculate_recall_at_1(predicted_indices, ground_truth_indices):
    """Calculate 1-Recall@1: proportion of queries where exact nearest neighbor is retrieved as top-1"""
    correct = 0
    total = len(predicted_indices)
    
    for i in range(total):
        if predicted_indices[i][0] == ground_truth_indices[i][0]:
            correct += 1
    
    return correct / total

def calculate_qps(query_time, num_queries):
    """Calculate Queries Per Second"""
    return num_queries / query_time

def evaluate_hnsw(base_vectors, query_vectors, M=32, efSearch=200, efConstruction=200):
    """Evaluate HNSW with given parameters"""
    d = base_vectors.shape[1]
    
    # Initialize HNSW index
    index = faiss.IndexHNSWFlat(d, M)
    index.hnsw.efConstruction = efConstruction
    index.hnsw.efSearch = efSearch
    
    # Build index
    print(f"Building HNSW index with M={M}, efSearch={efSearch}...")
    build_start = time.time()
    index.add(base_vectors)
    build_time = time.time() - build_start
    print(f"HNSW index built in {build_time:.2f} seconds")
    
    # Perform search
    k = 1  # We only need top-1 for Recall@1
    search_start = time.time()
    distances, indices = index.search(query_vectors, k)
    search_time = time.time() - search_start
    
    qps = calculate_qps(search_time, len(query_vectors))
    
    return indices, qps, build_time

def evaluate_lsh(base_vectors, query_vectors, nbits=64):
    """Evaluate LSH with given parameters"""
    d = base_vectors.shape[1]
    
    # Initialize LSH index
    index = faiss.IndexLSH(d, nbits)
    
    # Build index
    print(f"Building LSH index with nbits={nbits}...")
    build_start = time.time()
    index.add(base_vectors)
    build_time = time.time() - build_start
    print(f"LSH index built in {build_time:.2f} seconds")
    
    # Perform search
    k = 1  # We only need top-1 for Recall@1
    search_start = time.time()
    distances, indices = index.search(query_vectors, k)
    search_time = time.time() - search_start
    
    qps = calculate_qps(search_time, len(query_vectors))
    
    return indices, qps, build_time

def run_comparison():
    """Run comprehensive comparison between HNSW and LSH"""
    
    # Load data
    print("Loading SIFT1M dataset...")
    base_vectors = fvecs_read('sift/sift_base.fvecs')
    query_vectors = fvecs_read('sift/sift_query.fvecs')
    ground_truth = ivecs_read('sift/sift_groundtruth.ivecs')
    
    print(f"Loaded {base_vectors.shape[0]} base vectors")
    print(f"Loaded {query_vectors.shape[0]} query vectors")
    print(f"Loaded ground truth for {ground_truth.shape[0]} queries")
    
    # HNSW evaluation with M=32, varying efSearch
    print("\n" + "="*50)
    print("Evaluating HNSW with M=32, varying efSearch")
    print("="*50)
    
    hnsw_results = []
    efSearch_values = [10, 50, 100, 200]
    
    for efSearch in efSearch_values:
        print(f"\nHNSW: M=32, efSearch={efSearch}")
        indices, qps, build_time = evaluate_hnsw(base_vectors, query_vectors, M=32, efSearch=efSearch)
        recall = calculate_recall_at_1(indices, ground_truth)
        
        result = {
            'algorithm': 'HNSW',
            'M': 32,
            'efSearch': efSearch,
            'recall': recall,
            'qps': qps,
            'build_time': build_time
        }
        hnsw_results.append(result)
        
        print(f"Recall@1: {recall:.4f}")
        print(f"QPS: {qps:.2f}")
        print(f"Build time: {build_time:.2f}s")
    
    # LSH evaluation with varying nbits
    print("\n" + "="*50)
    print("Evaluating LSH with varying nbits")
    print("="*50)
    
    lsh_results = []
    nbits_values = [32, 64, 512, 768]
    
    for nbits in nbits_values:
        print(f"\nLSH: nbits={nbits}")
        indices, qps, build_time = evaluate_lsh(base_vectors, query_vectors, nbits=nbits)
        recall = calculate_recall_at_1(indices, ground_truth)
        
        result = {
            'algorithm': 'LSH',
            'nbits': nbits,
            'recall': recall,
            'qps': qps,
            'build_time': build_time
        }
        lsh_results.append(result)
        
        print(f"Recall@1: {recall:.4f}")
        print(f"QPS: {qps:.2f}")
        print(f"Build time: {build_time:.2f}s")
    
    # Create visualization
    print("\n" + "="*50)
    print("Creating QPS vs Recall visualization")
    print("="*50)
    
    plt.figure(figsize=(12, 8))
    
    # Plot HNSW results
    hnsw_recalls = [r['recall'] for r in hnsw_results]
    hnsw_qps = [r['qps'] for r in hnsw_results]
    plt.scatter(hnsw_recalls, hnsw_qps, c='blue', s=100, alpha=0.7, label='HNSW (M=32)')
    
    # Add labels for HNSW points
    for i, (recall, qps) in enumerate(zip(hnsw_recalls, hnsw_qps)):
        plt.annotate(f'efSearch={efSearch_values[i]}', (recall, qps), 
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    # Plot LSH results
    lsh_recalls = [r['recall'] for r in lsh_results]
    lsh_qps = [r['qps'] for r in lsh_results]
    plt.scatter(lsh_recalls, lsh_qps, c='red', s=100, alpha=0.7, label='LSH')
    
    # Add labels for LSH points
    for i, (recall, qps) in enumerate(zip(lsh_recalls, lsh_qps)):
        plt.annotate(f'nbits={nbits_values[i]}', (recall, qps), 
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    plt.xlabel('1-Recall@1', fontsize=12)
    plt.ylabel('Queries Per Second (QPS)', fontsize=12)
    plt.title('ANN Algorithm Comparison: HNSW vs LSH\nQPS vs Recall Trade-off', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save plot
    plt.savefig('ann_comparison.png', dpi=300, bbox_inches='tight')
    print("Plot saved as 'ann_comparison.png'")
    
    # Print summary table
    print("\n" + "="*80)
    print("SUMMARY RESULTS")
    print("="*80)
    
    print("\nHNSW Results (M=32):")
    print("efSearch\tRecall@1\tQPS\t\tBuild Time (s)")
    print("-" * 50)
    for result in hnsw_results:
        print(f"{result['efSearch']}\t\t{result['recall']:.4f}\t\t{result['qps']:.2f}\t\t{result['build_time']:.2f}")
    
    print("\nLSH Results:")
    print("nbits\t\tRecall@1\tQPS\t\tBuild Time (s)")
    print("-" * 50)
    for result in lsh_results:
        print(f"{result['nbits']}\t\t{result['recall']:.4f}\t\t{result['qps']:.2f}\t\t{result['build_time']:.2f}")
    
    return hnsw_results, lsh_results

if __name__ == "__main__":
    hnsw_results, lsh_results = run_comparison()
