import os
import matplotlib.pyplot as plt
import pandas as pd
from typing import Dict, Any

class Task2Visualizer:
    """
    Visualization Utility for Task 2 Catalog Deduplication.
    Generates comparison charts before and after catalog cleaning.
    """
    @staticmethod
    def plot_deduplication_summary(original_count: int, unique_count: int, clusters: Dict[int, Dict[str, Any]], save_path: str = None):
        """
        Plots catalog size reduction and duplicate cluster counts.
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # 1. Bar chart: Raw Catalog vs Unique Catalog
        categories = ["Raw Marketplace Catalog", "Clean Unique Catalog"]
        counts = [original_count, unique_count]
        colors = ["#e74c3c", "#2ecc71"]

        axes[0].bar(categories, counts, color=colors, width=0.5)
        axes[0].set_ylabel("Product Count", fontsize=11)
        axes[0].set_title("Catalog Reduction via Embedding Deduplication", fontsize=12, fontweight="bold")
        for i, v in enumerate(counts):
            axes[0].text(i, v + 0.3, str(v), ha="center", fontweight="bold", fontsize=11)
        axes[0].set_ylim(0, max(counts) + 5)

        # 2. Cluster Breakdown
        dup_clusters = [c for c in clusters.values() if c["total_duplicates"] > 1]
        titles = [c["canonical_title"] for c in dup_clusters]
        dup_counts = [c["total_duplicates"] for c in dup_clusters]

        if titles:
            axes[1].barh(titles, dup_counts, color="#3498db")
            axes[1].set_xlabel("Number of Duplicate Seller Listings Merged", fontsize=11)
            axes[1].set_title("Top Grouped Duplicate Clusters", fontsize=12, fontweight="bold")
            for i, v in enumerate(dup_counts):
                axes[1].text(v + 0.1, i, f"{v} items", va="center", fontweight="bold")
        else:
            axes[1].text(0.5, 0.5, "No Duplicate Clusters Found", ha="center", va="center")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=150)
            print(f"Task 2 visualization saved to {save_path}")

        return fig
