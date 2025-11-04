import faiss
import numpy as np

def fvecs_read(filename):
    """Read fvecs file format used by SIFT dataset"""
    return np.fromfile(filename, dtype=np.float32).reshape(-1, 128 + 1)[:, 1:]

def evaluate_hnsw():
    # Define parameters
    d = 128  # Dimension of SIFT vectors
    M = 16
    efConstruction = 200
    efSearch = 200
    
    # Initialize HNSW index without product quantization
    index = faiss.IndexHNSWFlat(d, M)
    index.hnsw.efConstruction = efConstruction
    index.hnsw.efSearch = efSearch
    
    # Load base vectors (database/train embeddings)
    print("Loading base vectors...")
    base_vectors = fvecs_read('../sift/sift_base.fvecs')
    print(f"Loaded {base_vectors.shape[0]} base vectors")
    
    # Add vectors to index
    print("Building HNSW index...")
    index.add(base_vectors)
    print("Index built successfully")
    
    # Load query vectors
    print("Loading query vectors...")
    query_vectors = fvecs_read('../sift/sift_query.fvecs')
    print(f"Loaded {query_vectors.shape[0]} query vectors")
    
    # Perform search for first query vector
    k = 10  # Number of nearest neighbors to retrieve
    print(f"Searching for {k} nearest neighbors...")
    distances, indices = index.search(query_vectors[:1], k)  # Search only first query
    
    # Write results to output.txt
    with open("output.txt", "w") as f:
        for idx in indices[0]:
            f.write(f"{idx}\n")
    
    print(f"Results written to output.txt: {indices[0].tolist()}")

if __name__ == "__main__":
    evaluate_hnsw()
