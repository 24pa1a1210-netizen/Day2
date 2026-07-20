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
        """
        Plots the input product alongside its complementary recommendations with text descriptions and scores.
        """
        anchor = rec_data["anchor_product"]
        recs = rec_data["recommended_products"]
        total_items = 1 + len(recs)

        fig, axes = plt.subplots(1, total_items, figsize=(4 * total_items, 6))
        if total_items == 1:
            axes = [axes]

        # 1. Plot Anchor Product
        anchor_img_path = os.path.join(self.images_dir, anchor["filename"])
        if os.path.exists(anchor_img_path):
            img = Image.open(anchor_img_path)
            axes[0].imshow(img)
        else:
            axes[0].text(0.5, 0.5, "Image Not Found", ha="center", va="center")
        
        axes[0].set_title(f"INPUT PRODUCT\n{anchor['productDisplayName']}\n({anchor['articleType']})", fontsize=10, fontweight="bold", color="darkblue")
        axes[0].axis("off")

        # 2. Plot Complementary Recommended Products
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
        
        return fig
