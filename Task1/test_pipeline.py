import sys
import os
import site

user_site = site.getusersitepackages()
if os.path.exists(user_site) and user_site not in sys.path:
    sys.path.insert(0, user_site)

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.data_loader import ProductDataLoader
from src.embeddings import MultimodalEmbeddingEngine
from src.recommendation_engine import SmartRecommendationEngine
from src.visualization import RecommendationVisualizer
from src.catalog_deduplicator import UniqueCatalogDeduplicator
from src.reverse_search import ReverseProductSearchEngine

def main():
    print("=== Testing Task 1: Smart Product Recommendation System ===")
    
    loader = ProductDataLoader(data_dir="./data")
    df = loader.load_or_create_dataset(num_samples=20)
    print(f"Loaded catalog containing {len(df)} products.")
    
    embedder = MultimodalEmbeddingEngine(use_clip_if_available=False)
    text_embeds, image_embeds = embedder.compute_catalog_embeddings(df, loader.images_dir)
    print(f"Computed embeddings shape: Text {text_embeds.shape}, Image {image_embeds.shape}")
    
    rec_engine = SmartRecommendationEngine(df, text_embeds, image_embeds)
    rec_result = rec_engine.recommend_complementary_products(query_product_id=1001, top_k=3)
    
    print("\n--- Task 1: Smart Product Recommendations ---")
    print(f"Input Product: {rec_result['anchor_product']['productDisplayName']} ({rec_result['anchor_product']['articleType']})")
    print("Recommended Complementary Products:")
    for item in rec_result["recommended_products"]:
        print(f" - [{item['compatibility_score']}] {item['productDisplayName']} ({item['articleType']})")
        print(f"   Reasoning: {item['explanation']}")

    visualizer = RecommendationVisualizer(images_dir=loader.images_dir)
    os.makedirs("./data/output", exist_ok=True)
    visualizer.visualize_recommendation_result(rec_result, save_path="./data/output/task1_recommendations.png")

    print("\n[OK] Task 1 Execution Completed Successfully!")

if __name__ == "__main__":
    main()
