import numpy as np
import matplotlib.pyplot as plt

def analyze_results():
    """Analyze and visualize the ANN comparison results in detail"""
    
    # Results from the evaluation
    hnsw_results = [
        {'efSearch': 10, 'recall': 0.8488, 'qps': 140695.11, 'build_time': 70.86},
        {'efSearch': 50, 'recall': 0.9765, 'qps': 42343.14, 'build_time': 69.42},
        {'efSearch': 100, 'recall': 0.9892, 'qps': 20460.94, 'build_time': 73.43},
        {'efSearch': 200, 'recall': 0.9919, 'qps': 12459.37, 'build_time': 73.50}
    ]
    
    lsh_results = [
        {'nbits': 32, 'recall': 0.0077, 'qps': 7444.18, 'build_time': 0.10},
        {'nbits': 64, 'recall': 0.0425, 'qps': 7010.93, 'build_time': 0.09},
        {'nbits': 512, 'recall': 0.3252, 'qps': 3258.91, 'build_time': 0.40},
        {'nbits': 768, 'recall': 0.3958, 'qps': 1458.84, 'build_time': 0.59}
    ]
    
    # Create detailed analysis plots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: QPS vs Recall (main comparison)
    hnsw_recalls = [r['recall'] for r in hnsw_results]
    hnsw_qps = [r['qps'] for r in hnsw_results]
    lsh_recalls = [r['recall'] for r in lsh_results]
    lsh_qps = [r['qps'] for r in lsh_results]
    
    ax1.scatter(hnsw_recalls, hnsw_qps, c='blue', s=100, alpha=0.7, label='HNSW (M=32)')
    ax1.scatter(lsh_recalls, lsh_qps, c='red', s=100, alpha=0.7, label='LSH')
    
    # Add labels
    efSearch_values = [10, 50, 100, 200]
    nbits_values = [32, 64, 512, 768]
    
    for i, (recall, qps) in enumerate(zip(hnsw_recalls, hnsw_qps)):
        ax1.annotate(f'efSearch={efSearch_values[i]}', (recall, qps), 
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    for i, (recall, qps) in enumerate(zip(lsh_recalls, lsh_qps)):
        ax1.annotate(f'nbits={nbits_values[i]}', (recall, qps), 
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    ax1.set_xlabel('1-Recall@1')
    ax1.set_ylabel('Queries Per Second (QPS)')
    ax1.set_title('ANN Algorithm Comparison: QPS vs Recall')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Plot 2: Recall vs efSearch (HNSW)
    ax2.plot(efSearch_values, hnsw_recalls, 'bo-', linewidth=2, markersize=8)
    ax2.set_xlabel('efSearch')
    ax2.set_ylabel('1-Recall@1')
    ax2.set_title('HNSW: Recall vs efSearch (M=32)')
    ax2.grid(True, alpha=0.3)
    ax2.set_xscale('log')
    
    # Plot 3: Recall vs nbits (LSH)
    ax3.plot(nbits_values, lsh_recalls, 'ro-', linewidth=2, markersize=8)
    ax3.set_xlabel('nbits')
    ax3.set_ylabel('1-Recall@1')
    ax3.set_title('LSH: Recall vs nbits')
    ax3.grid(True, alpha=0.3)
    ax3.set_xscale('log')
    
    # Plot 4: Build Time Comparison
    hnsw_build_times = [r['build_time'] for r in hnsw_results]
    lsh_build_times = [r['build_time'] for r in lsh_results]
    
    x_pos = np.arange(len(efSearch_values))
    width = 0.35
    
    ax4.bar(x_pos - width/2, hnsw_build_times, width, label='HNSW', alpha=0.7)
    ax4.bar(x_pos + width/2, lsh_build_times, width, label='LSH', alpha=0.7)
    
    ax4.set_xlabel('Parameter Value')
    ax4.set_ylabel('Build Time (seconds)')
    ax4.set_title('Index Build Time Comparison')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f'HNSW: {ef}\nLSH: {nb}' for ef, nb in zip(efSearch_values, nbits_values)])
    ax4.legend()
    ax4.set_yscale('log')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('detailed_analysis.png', dpi=300, bbox_inches='tight')
    print("Detailed analysis plot saved as 'detailed_analysis.png'")
    
    # Print detailed analysis
    print("\n" + "="*80)
    print("DETAILED ANALYSIS")
    print("="*80)
    
    print("\n1. HNSW Performance Analysis:")
    print("   - Higher efSearch values significantly improve recall (0.85 → 0.99)")
    print("   - Trade-off: Higher efSearch reduces QPS (140K → 12K)")
    print("   - Build time remains relatively constant (~70s)")
    print("   - Best balance: efSearch=50 (97.7% recall, 42K QPS)")
    
    print("\n2. LSH Performance Analysis:")
    print("   - Higher nbits improve recall but with diminishing returns")
    print("   - Recall increases: 0.8% → 39.6% (much lower than HNSW)")
    print("   - QPS decreases significantly with higher nbits")
    print("   - Build time is extremely fast (<1s)")
    
    print("\n3. Algorithm Comparison:")
    print("   - HNSW: Superior accuracy (up to 99.2% recall)")
    print("   - HNSW: Higher QPS at moderate accuracy levels")
    print("   - LSH: Much faster index construction")
    print("   - LSH: Lower memory usage due to hashing")
    
    print("\n4. Use Case Recommendations:")
    print("   - High accuracy needed: Use HNSW with efSearch=100-200")
    print("   - Fast construction needed: Use LSH")
    print("   - Memory constrained: Use LSH")
    print("   - Balanced performance: Use HNSW with efSearch=50")

if __name__ == "__main__":
    analyze_results()
