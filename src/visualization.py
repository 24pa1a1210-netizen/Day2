import os
import matplotlib.pyplot as plt
from PIL import Image
from typing import Dict, Any

class RecommendationVisualizer:
    """
    Visualization Utility for Task 1 Recommendations.
    Generates clean visual plots showing anchor product and complementary recommendations.
    """
    def __init__(self, images_dir: str):
        self.images_dir = images_dir

    def visualize_recommendation_result(self, rec_data: Dict[str, Any], save_path: str = None):
        anchor = rec_data["anchor_product"]
        recs = rec_data["recommended_products"]
        total_items = 1 + len(recs)

        fig, axes = plt.subplots(1, total_items, figsize=(4 * total_items, 6))
        if total_items == 1:
            axes = [axes]

        anchor_img_path = os.path.join(self.images_dir, anchor["filename"])
        if os.path.exists(anchor_img_path):
            img = Image.open(anchor_img_path)
            axes[0].imshow(img)
        else:
            axes[0].text(0.5, 0.5, "Image Not Found", ha="center", va="center")
        
        axes[0].set_title(f"INPUT PRODUCT\n{anchor['productDisplayName']}\n({anchor['articleType']})", fontsize=10, fontweight="bold", color="darkblue")
        axes[0].axis("off")

        for idx, rec in enumerate(recs):
            ax = axes[idx + 1]
            rec_img_path = os.path.join(self.images_dir, rec["filename"])
            if os.path.exists(rec_img_path):
                img = Image.open(rec_img_path)
                ax.imshow(img)
            else:
                ax.text(0.5, 0.5, "Image Not Found", ha="center", va="center")
            
            title = (
                f"RECOMMENDED #{idx+1}\n"
                f"{rec['productDisplayName']}\n"
                f"Score: {rec['compatibility_score']:.2f}"
            )
            ax.set_title(title, fontsize=10, fontweight="bold", color="darkgreen")
            ax.axis("off")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=150)
            print(f"Visualization saved to {save_path}")
        
        plt.close(fig)
        return None

class Task2Visualizer:
    """
    Visualization Utility for Task 2 Catalog Deduplication.
    Generates comparison charts before and after catalog cleaning.
    """
    @staticmethod
    def plot_deduplication_summary(original_count: int, unique_count: int, clusters: Dict[int, Dict[str, Any]], save_path: str = None):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        categories = ["Raw Marketplace Catalog", "Clean Unique Catalog"]
        counts = [original_count, unique_count]
        colors = ["#e74c3c", "#2ecc71"]

        axes[0].bar(categories, counts, color=colors, width=0.5)
        axes[0].set_ylabel("Product Count", fontsize=11)
        axes[0].set_title("Catalog Reduction via Embedding Deduplication", fontsize=12, fontweight="bold")
        for i, v in enumerate(counts):
            axes[0].text(i, v + 0.3, str(v), ha="center", fontweight="bold", fontsize=11)
        axes[0].set_ylim(0, max(counts) + 5)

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

        plt.close(fig)
        return None

class SearchResultVisualizer:
    """
    Visualization Utility for Task 3 Reverse Product Search.
    Plots top retrieved products for a given text search query.
    """
    def __init__(self, images_dir: str):
        self.images_dir = images_dir

    def visualize_search_results(self, search_data: Dict[str, Any], save_path: str = None):
        query = search_data.get("input_query", "")
        matches = search_data.get("top_matching_products", [])
        total = len(matches)

        if total == 0:
            print("No matches to visualize.")
            return

        fig, axes = plt.subplots(1, total, figsize=(4 * total, 5))
        if total == 1:
            axes = [axes]

        fig.suptitle(f"Search Results for Query: '{query}'", fontsize=14, fontweight="bold", y=1.03)

        for idx, item in enumerate(matches):
            ax = axes[idx]
            img_path = os.path.join(self.images_dir, item["filename"])
            if os.path.exists(img_path):
                img = Image.open(img_path)
                ax.imshow(img)
            else:
                ax.text(0.5, 0.5, "Image Not Found", ha="center", va="center")
            
            title = (
                f"Rank #{item['rank']}\n"
                f"{item['productDisplayName']}\n"
                f"Score: {item['relevance_score']:.4f}"
            )
            ax.set_title(title, fontsize=10, fontweight="bold", color="darkblue")
            ax.axis("off")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=150)
            print(f"Task 3 search visualization saved to {save_path}")

        plt.close(fig)
        return None
