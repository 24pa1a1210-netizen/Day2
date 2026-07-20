import re
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import AgglomerativeClustering

class UniqueCatalogDeduplicator:
    """
    Task 2: Unique Product Catalog Creation.
    Deduplicates raw multi-seller marketplace listings using CLIP/Text embeddings
    and groups duplicate products into a clean catalog of unique canonical items.
    """
    def __init__(self, catalog_df: pd.DataFrame, text_embeddings: np.ndarray, similarity_threshold: float = 0.85):
        self.df = catalog_df.reset_index(drop=True)
        self.embeddings = text_embeddings
        self.similarity_threshold = similarity_threshold

    def create_unique_catalog(self) -> Tuple[pd.DataFrame, Dict[int, Dict[str, Any]]]:
        """
        Processes catalog embeddings and generates:
        1. Clean unique catalog DataFrame.
        2. Cluster breakdown dictionary mapping duplicate IDs to canonical product titles.
        """
        # Pairwise cosine similarity matrix
        sim_matrix = cosine_similarity(self.embeddings)
        dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 1.0)

        # Distance threshold for Agglomerative Clustering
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
            canonical_item = group.iloc[0].to_dict()
            
            # Clean trailing seller variant suffixes like " A", " B", " C", " (Seller B)"
            raw_title = canonical_item["productDisplayName"]
            clean_title = re.sub(r'\s+[A-C]$', '', raw_title)
            clean_title = re.sub(r'\s+\(Seller\s+[A-C]\)$', '', clean_title)
            clean_title = re.sub(r'\s+\(Edition\s+\d+\)$', '', clean_title)

            canonical_item["canonical_title"] = clean_title
            unique_rows.append(canonical_item)

            clusters_breakdown[cluster_id] = {
                "canonical_title": clean_title,
                "total_duplicates": len(group),
                "seller_variants": group[["id", "productDisplayName", "seller"]].to_dict(orient="records")
            }

        unique_catalog_df = pd.DataFrame(unique_rows).drop(columns=["cluster_id"]).reset_index(drop=True)
        return unique_catalog_df, clusters_breakdown
