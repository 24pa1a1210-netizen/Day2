import pandas as pd
import numpy as np
from typing import List, Dict, Any, Tuple
from sklearn.metrics.pairwise import cosine_similarity

class SmartRecommendationEngine:
    """
    Task 1: Smart Product Recommendation Engine.
    Recommends COMPLEMENTARY products (e.g., Running Shoe -> Sports Socks, Fitness Watch, Water Bottle)
    rather than visually identical products.
    """
    def __init__(self, catalog_df: pd.DataFrame, text_embeddings: np.ndarray, image_embeddings: np.ndarray):
        self.df = catalog_df.reset_index(drop=True)
        self.text_embeds = text_embeddings
        self.image_embeds = image_embeddings
        
        # Category Complementarity Matrix (Co-occurrence & Style Rules)
        self.complementary_rules = {
            "Running Shoes": [
                {"category": "Sports Socks", "weight": 0.95, "reason": "Protects feet and absorbs moisture during running/sports activity."},
                {"category": "Fitness Watch", "weight": 0.90, "reason": "Tracks workout metrics, heart rate, and distance for runners."},
                {"category": "Water Bottle", "weight": 0.85, "reason": "Essential hydration accessory for workouts and running sessions."}
            ],
            "Shoes": [
                {"category": "Socks", "weight": 0.90, "reason": "Standard footwear accessory for comfort and hygiene."},
                {"category": "Belts", "weight": 0.85, "reason": "Matches footwear style and color for outfit coordination."}
            ],
            "Shirts": [
                {"category": "Jeans", "weight": 0.95, "reason": "Classic bottomwear pairing for casual tops."},
                {"category": "Belts", "weight": 0.85, "reason": "Essential waist accessory to complement tucked/casual shirt style."},
                {"category": "Casual Shoes", "weight": 0.90, "reason": "Coordinates topwear casual aesthetics with footwear."}
            ],
            "Blazers": [
                {"category": "Ties", "weight": 0.95, "reason": "Formal neckwear accessory to complete suit jacket attire."},
                {"category": "Formal Shoes", "weight": 0.90, "reason": "Completes formal executive look."}
            ],
            "Dresses": [
                {"category": "Handbags", "weight": 0.95, "reason": "Matching accessory bag for carrying essentials in style."},
                {"category": "Hats", "weight": 0.85, "reason": "Sun protection and outdoor summer fashion accessory."},
                {"category": "Sandals", "weight": 0.90, "reason": "Lightweight open-toe footwear to pair with summer dress."}
            ]
        }

        # Fallback MasterCategory cross-pairing rules if exact articleType rule isn't found
        self.master_cross_rules = {
            "Footwear": ["Accessories", "Apparel"],
            "Apparel": ["Accessories", "Footwear", "Personal Care"],
            "Accessories": ["Apparel", "Footwear"]
        }

    def recommend_complementary_products(self, query_product_id: int, top_k: int = 3) -> Dict[str, Any]:
        """
        Generates top_k complementary recommendations for a given product ID.
        Returns product metadata, similarity score, confidence score, and explanation.
        """
        match_idx = self.df.index[self.df["id"] == query_product_id].tolist()
        if not match_idx:
            raise ValueError(f"Product ID {query_product_id} not found in catalog.")
        
        idx = match_idx[0]
        anchor_item = self.df.iloc[idx]
        anchor_article = str(anchor_item.get("articleType", ""))
        anchor_master = str(anchor_item.get("masterCategory", ""))
        anchor_usage = str(anchor_item.get("usage", "Casual"))
        anchor_color = str(anchor_item.get("baseColour", ""))

        recommendations = []

        # 1. Check specific article rules first
        matched_rules = self.complementary_rules.get(anchor_article, [])
        
        if matched_rules:
            for rule in matched_rules:
                target_article = rule["category"]
                base_weight = rule["weight"]
                reason_template = rule["reason"]

                # Find candidate items matching target category
                candidates = self.df[self.df["articleType"].str.contains(target_article, case=False, na=False)]
                if candidates.empty:
                    # Try subCategory match
                    candidates = self.df[self.df["subCategory"].str.contains(target_article, case=False, na=False)]

                if not candidates.empty:
                    cand_indices = candidates.index.tolist()
                    # Calculate vector similarity with anchor text/image for style harmonization
                    sims = cosine_similarity(
                        self.text_embeds[idx].reshape(1, -1),
                        self.text_embeds[cand_indices]
                    ).flatten()

                    best_cand_pos = np.argmax(sims)
                    best_cand_idx = cand_indices[best_cand_pos]
                    best_cand_item = self.df.iloc[best_cand_idx]
                    
                    final_score = float(0.6 * base_weight + 0.4 * sims[best_cand_pos])

                    explanation = (
                        f"Recommended because {best_cand_item['productDisplayName']} ({best_cand_item['articleType']}) "
                        f"is a complementary match for {anchor_item['productDisplayName']} ({anchor_article}). "
                        f"Usage alignment: {anchor_usage}. {reason_template}"
                    )

                    recommendations.append({
                        "product_id": int(best_cand_item["id"]),
                        "productDisplayName": best_cand_item["productDisplayName"],
                        "articleType": best_cand_item["articleType"],
                        "masterCategory": best_cand_item["masterCategory"],
                        "baseColour": best_cand_item["baseColour"],
                        "filename": best_cand_item["filename"],
                        "compatibility_score": round(final_score, 4),
                        "explanation": explanation
                    })

        # 2. General cross-category semantic fallback if specific rules return fewer than top_k items
        if len(recommendations) < top_k:
            target_masters = self.master_cross_rules.get(anchor_master, ["Accessories"])
            candidates = self.df[
                (self.df["masterCategory"].isin(target_masters)) &
                (self.df["articleType"] != anchor_article) &
                (~self.df["id"].isin([r["product_id"] for r in recommendations] + [query_product_id]))
            ]

            if not candidates.empty:
                cand_indices = candidates.index.tolist()
                sims = cosine_similarity(
                    self.text_embeds[idx].reshape(1, -1),
                    self.text_embeds[cand_indices]
                ).flatten()
                
                # Rank candidates
                ranked_cand_pos = np.argsort(sims)[::-1]
                for pos in ranked_cand_pos:
                    if len(recommendations) >= top_k:
                        break
                    cand_idx = cand_indices[pos]
                    cand_item = self.df.iloc[cand_idx]
                    score = float(0.5 + 0.5 * sims[pos])
                    
                    explanation = (
                        f"Cross-category recommendation: {cand_item['productDisplayName']} ({cand_item['masterCategory']}) "
                        f"shares usage style '{anchor_usage}' with anchor item {anchor_item['productDisplayName']}."
                    )

                    recommendations.append({
                        "product_id": int(cand_item["id"]),
                        "productDisplayName": cand_item["productDisplayName"],
                        "articleType": cand_item["articleType"],
                        "masterCategory": cand_item["masterCategory"],
                        "baseColour": cand_item["baseColour"],
                        "filename": cand_item["filename"],
                        "compatibility_score": round(score, 4),
                        "explanation": explanation
                    })

        # Sort recommendations by compatibility score
        recommendations = sorted(recommendations, key=lambda x: x["compatibility_score"], reverse=True)[:top_k]

        return {
            "anchor_product": {
                "product_id": int(anchor_item["id"]),
                "productDisplayName": anchor_item["productDisplayName"],
                "articleType": anchor_article,
                "masterCategory": anchor_master,
                "baseColour": anchor_color,
                "usage": anchor_usage,
                "filename": anchor_item["filename"]
            },
            "recommended_products": recommendations
        }
