import pandas as pd
import numpy as np
from typing import List, Dict, Any
from sklearn.metrics.pairwise import cosine_similarity
from src.embeddings import MultimodalEmbeddingEngine

class ReverseProductSearchEngine:
    """
    Task 3: Reverse Product Search Engine.
    Allows users to search product catalog using natural language text queries
    (e.g., "blue casual shirt") using CLIP text-image joint embeddings.
    """
    def __init__(self, catalog_df: pd.DataFrame, catalog_embeddings: np.ndarray, embedder: MultimodalEmbeddingEngine):
        self.df = catalog_df.reset_index(drop=True)
        self.catalog_embeddings = catalog_embeddings
        self.embedder = embedder

    def search(self, query_text: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Executes text query search against product embeddings and returns ranked matching products.
        """
        query_vector = self.embedder.get_text_embedding(query_text)
        sims = cosine_similarity(query_vector, self.catalog_embeddings).flatten()
        
        top_indices = np.argsort(sims)[::-1][:top_k]

        matches = []
        for rank, idx in enumerate(top_indices, 1):
            row = self.df.iloc[idx]
            matches.append({
                "rank": rank,
                "product_id": int(row["id"]),
                "productDisplayName": row["productDisplayName"],
                "articleType": row.get("articleType", ""),
                "masterCategory": row.get("masterCategory", ""),
                "baseColour": row.get("baseColour", ""),
                "filename": row.get("filename", ""),
                "relevance_score": round(float(sims[idx]), 4)
            })

        return {
            "input_query": query_text,
            "total_matches": len(matches),
            "top_matching_products": matches
        }
