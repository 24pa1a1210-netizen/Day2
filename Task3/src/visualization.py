import os
import matplotlib.pyplot as plt
from PIL import Image
from typing import Dict, Any

class SearchResultVisualizer:
    """
    Visualization Utility for Task 3 Reverse Product Search.
    Plots top retrieved products for a given text search query.
    """
    def __init__(self, images_dir: str):
        self.images_dir = images_dir

    def visualize_search_results(self, search_data: Dict[str, Any], save_path: str = None):
        query = search_data["input_query"]
        matches = search_data["top_matching_products"]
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

        return fig
