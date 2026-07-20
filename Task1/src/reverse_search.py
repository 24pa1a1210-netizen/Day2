import pandas as pd
import numpy as np
from typing import List, Dict, Any
from sklearn.metrics.pairwise import cosine_similarity
from src.embeddings import MultimodalEmbeddingEngine

class ReverseProductSearchEngine:
    """
    Task 3 Baseline: Reverse Product Search Engine.
    Enables users to search product catalog using text queries via CLIP text-to-image/text embeddings.
    """
    def __init__(self, catalog_df: pd.DataFrame, catalog_embeddings: np.ndarray, embedder: MultimodalEmbeddingEngine):
        self.df = catalog_df.reset_index(drop=True)
        self.catalog_embeddings = catalog_embeddings
        self.embedder = embedder

    def search(self, query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieves top_k product matches given a free-form natural language text query.
        """
        query_vector = self.embedder.get_text_embedding(query_text)
        sims = cosine_similarity(query_vector, self.catalog_embeddings).flatten()
        
        top_indices = np.argsort(sims)[::-1][:top_k]

        results = []
        for rank, idx in enumerate(top_indices, 1):
            row = self.df.iloc[idx]
            results.append({
                "rank": rank,
                "product_id": int(row["id"]),
                "productDisplayName": row["productDisplayName"],
                "articleType": row.get("articleType", ""),
                "masterCategory": row.get("masterCategory", ""),
                "baseColour": row.get("baseColour", ""),
                "filename": row.get("filename", ""),
                "relevance_score": round(float(sims[idx]), 4)
            })

        return results
