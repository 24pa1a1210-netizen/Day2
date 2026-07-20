import sys
import os
import site

# Ensure user site-packages directory is in sys.path
user_site = site.getusersitepackages()
if os.path.exists(user_site) and user_site not in sys.path:
    sys.path.insert(0, user_site)

sys.path.insert(0, os.path.abspath("."))

from src.data_loader import ProductDataLoader
from src.embeddings import MultimodalEmbeddingEngine
from src.recommendation_engine import SmartRecommendationEngine
from src.visualization import RecommendationVisualizer
from src.catalog_deduplicator import UniqueCatalogDeduplicator
from src.reverse_search import ReverseProductSearchEngine

def main():
    print("=== Testing AI Product Intelligence System Pipeline ===")
    
    # 1. Load Data
    loader = ProductDataLoader(data_dir="./data")
    df = loader.load_or_create_dataset(num_samples=20)
    print(f"Loaded catalog containing {len(df)} products.")
    
    # 2. Embeddings
    embedder = MultimodalEmbeddingEngine(use_clip_if_available=False) # fast local test mode
    text_embeds, image_embeds = embedder.compute_catalog_embeddings(df, loader.images_dir)
    print(f"Computed embeddings shape: Text {text_embeds.shape}, Image {image_embeds.shape}")
    
    # 3. Task 1: Smart Product Recommendation Engine
    rec_engine = SmartRecommendationEngine(df, text_embeds, image_embeds)
    # Search for Running Shoe product (ID 1001)
    rec_result = rec_engine.recommend_complementary_products(query_product_id=1001, top_k=3)
    
    print("\n--- Task 1: Smart Product Recommendations ---")
    print(f"Input Product: {rec_result['anchor_product']['productDisplayName']} ({rec_result['anchor_product']['articleType']})")
    print("Recommended Complementary Products:")
    for item in rec_result["recommended_products"]:
        print(f" - [{item['compatibility_score']}] {item['productDisplayName']} ({item['articleType']})")
        print(f"   Reasoning: {item['explanation']}")

    # Visualize Task 1
    visualizer = RecommendationVisualizer(images_dir=loader.images_dir)
    os.makedirs("./data/output", exist_ok=True)
    visualizer.visualize_recommendation_result(rec_result, save_path="./data/output/task1_recommendations.png")

    # 4. Task 2: Catalog Deduplication
    print("\n--- Task 2: Unique Product Catalog Creation ---")
    dedup = UniqueCatalogDeduplicator(df, text_embeds, similarity_threshold=0.85)
    unique_df, clusters = dedup.create_unique_catalog()
    print(f"Original catalog size: {len(df)} -> Clean Unique Catalog size: {len(unique_df)}")
    print("Sample Grouped Clusters:")
    for c_id, info in list(clusters.items())[:3]:
        print(f" Cluster {c_id}: {info['canonical_title']} (Contains {info['total_duplicates']} duplicates)")

    # 5. Task 3: Reverse Text Product Search
    print("\n--- Task 3: Reverse Product Search ---")
    search_engine = ReverseProductSearchEngine(df, text_embeds, embedder)
    query = "blue casual shirt"
    search_results = search_engine.search(query, top_k=3)
    matching_items = search_results["top_matching_products"] if isinstance(search_results, dict) else search_results
    print(f"Input Query: '{query}'")
    print("Top Matching Products:")
    for res in matching_items:
        print(f" {res['rank']}. {res['productDisplayName']} (Score: {res['relevance_score']})")

    print("\n[OK] All System Tests Passed Successfully!")

if __name__ == "__main__":
    main()
