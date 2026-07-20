import pandas as pd
import numpy as np
from typing import List, Dict, Any, Union
from sklearn.metrics.pairwise import cosine_similarity
from src.embeddings import MultimodalEmbeddingEngine

class ReverseProductSearchEngine:
    """
    Task 3: Reverse Product Search Engine.
    Enables users to search product catalog using text queries via CLIP text-to-image/text embeddings.
    """
    def __init__(self, catalog_df: pd.DataFrame, catalog_embeddings: np.ndarray, embedder: MultimodalEmbeddingEngine):
        self.df = catalog_df.reset_index(drop=True)
        self.catalog_embeddings = catalog_embeddings
        self.embedder = embedder

    def search(self, query_text: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Retrieves top_k product matches given a free-form natural language text query.
        Returns a dictionary with query metadata and top_matching_products list.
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
                "productDisplayName": str(row.get("productDisplayName", "")),
                "articleType": str(row.get("articleType", "")),
                "masterCategory": str(row.get("masterCategory", "")),
                "baseColour": str(row.get("baseColour", "")),
                "filename": str(row.get("filename", "")),
                "relevance_score": round(float(sims[idx]), 4)
            })

        return {
            "input_query": query_text,
            "total_matches": len(matches),
            "top_matching_products": matches
        }
