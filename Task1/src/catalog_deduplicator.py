import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import AgglomerativeClustering

class UniqueCatalogDeduplicator:
    """
    Task 2 Baseline: Unique Product Catalog Creation.
    Detects duplicate and near-duplicate products using multimodal/text embeddings
    and groups them into canonical unique product listings.
    """
    def __init__(self, catalog_df: pd.DataFrame, text_embeddings: np.ndarray, similarity_threshold: float = 0.85):
        self.df = catalog_df.reset_index(drop=True)
        self.embeddings = text_embeddings
        self.similarity_threshold = similarity_threshold

    def create_unique_catalog(self) -> Tuple[pd.DataFrame, Dict[int, List[Dict]]]:
        """
        Groups duplicate products and returns:
        1. Clean unique catalog (DataFrame with canonical representative item per cluster).
        2. Cluster breakdown dictionary showing grouped duplicates.
        """
        # Calculate pairwise cosine distance (1 - similarity)
        sim_matrix = cosine_similarity(self.embeddings)
        dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 1.0)

        # Distance threshold for clustering duplicates
        distance_threshold = 1.0 - self.similarity_threshold

        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="complete",
            distance_threshold=distance_threshold
        )
        
        labels = clustering.fit_predict(dist_matrix)
        self.df["cluster_id"] = labels

        unique_rows = []
        clusters_breakdown = {}

        for cluster_id, group in self.df.groupby("cluster_id"):
            # Choose canonical item (e.g. shortest or first title)
            canonical_item = group.iloc[0]
            unique_rows.append(canonical_item)
            
            clusters_breakdown[cluster_id] = {
                "canonical_title": canonical_item["productDisplayName"],
                "total_duplicates": len(group),
                "items": group[["id", "productDisplayName", "articleType"]].to_dict(orient="records")
            }

        unique_catalog_df = pd.DataFrame(unique_rows).drop(columns=["cluster_id"]).reset_index(drop=True)
        return unique_catalog_df, clusters_breakdown
