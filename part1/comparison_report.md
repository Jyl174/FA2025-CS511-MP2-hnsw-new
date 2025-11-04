# ANN Algorithm Comparison Report: HNSW vs LSH on SIFT1M Dataset

## Executive Summary

This report presents a comprehensive comparison between Hierarchical Navigable Small Worlds (HNSW) and Locality Sensitive Hashing (LSH) algorithms for approximate nearest neighbor search on the SIFT1M dataset. The evaluation measures 1-Recall@1 and Queries Per Second (QPS) under different parameter configurations.

## Dataset and Methodology

- **Dataset**: SIFT1M (1 million 128-dimensional vectors)
- **Base vectors**: 1,000,000 vectors for index construction
- **Query vectors**: 10,000 vectors for evaluation
- **Ground truth**: Available for calculating 1-Recall@1
- **Metrics**: 1-Recall@1 and QPS

## Algorithm Configurations

### HNSW Parameters
- **M**: 32 (fixed)
- **efSearch**: [10, 50, 100, 200] (varied)
- **efConstruction**: 200 (fixed)

### LSH Parameters
- **nbits**: [32, 64, 512, 768] (varied)

## Results Summary

### HNSW Results (M=32)

| efSearch | 1-Recall@1 | QPS      | Build Time (s) |
|----------|------------|----------|----------------|
| 10       | 0.8488     | 140,695  | 70.86          |
| 50       | 0.9765     | 42,343   | 69.42          |
| 100      | 0.9892     | 20,461   | 73.43          |
| 200      | 0.9919     | 12,459   | 73.50          |

### LSH Results

| nbits | 1-Recall@1 | QPS    | Build Time (s) |
|-------|------------|--------|----------------|
| 32    | 0.0077     | 7,444  | 0.10           |
| 64    | 0.0425     | 7,011  | 0.09           |
| 512   | 0.3252     | 3,259  | 0.40           |
| 768   | 0.3958     | 1,459  | 0.59           |

## Key Findings

### 1. Accuracy Performance
- **HNSW**: Achieves excellent accuracy (84.9% - 99.2% recall)
- **LSH**: Struggles with accuracy (0.8% - 39.6% recall)
- **Winner**: HNSW by a significant margin

### 2. Speed Performance
- **HNSW**: High QPS at moderate accuracy (140K QPS at 84.9% recall)
- **LSH**: Lower QPS overall, decreases with higher accuracy
- **Winner**: HNSW for most accuracy levels

### 3. Index Construction
- **HNSW**: Slow construction (~70 seconds)
- **LSH**: Extremely fast construction (<1 second)
- **Winner**: LSH by orders of magnitude

### 4. Memory Efficiency
- **HNSW**: Stores full vectors, higher memory usage
- **LSH**: Uses hash codes, much lower memory usage
- **Winner**: LSH

## Trade-off Analysis

### QPS vs Recall Trade-offs

1. **HNSW**: Clear trade-off between speed and accuracy
   - efSearch=10: Fast but moderate accuracy (84.9%)
   - efSearch=50: Good balance (97.7% recall, 42K QPS)
   - efSearch=200: High accuracy but slower (99.2%, 12K QPS)

2. **LSH**: Limited accuracy ceiling
   - Even with high nbits (768), recall only reaches 39.6%
   - QPS decreases significantly with higher nbits

## Recommendations

### Use HNSW when:
- High accuracy is required (>95% recall)
- Query throughput is important
- Index construction time is not critical
- Memory usage is not a constraint

### Use LSH when:
- Index construction must be very fast
- Memory usage is constrained
- Moderate accuracy is acceptable
- Real-time index updates are needed

### Optimal Configurations:
- **HNSW**: efSearch=50 (best balance of accuracy and speed)
- **LSH**: nbits=512 (reasonable accuracy with decent speed)

## Conclusion

HNSW demonstrates superior performance for approximate nearest neighbor search on the SIFT1M dataset, achieving both higher accuracy and better query throughput than LSH. However, LSH offers advantages in index construction speed and memory efficiency, making it suitable for scenarios where these factors are prioritized over search accuracy.

The choice between algorithms should be based on the specific requirements of the application, with HNSW being the preferred choice for most accuracy-critical applications, while LSH remains valuable for resource-constrained environments.
