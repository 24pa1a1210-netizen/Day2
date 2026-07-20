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

from src.data_loader import Task2DataLoader
from src.embeddings import MultimodalEmbeddingEngine
from src.catalog_deduplicator import UniqueCatalogDeduplicator
from src.visualization import Task2Visualizer

def main():
    print("=== Testing Task 2: Unique Product Catalog Creation ===")

    loader = Task2DataLoader(data_dir="./data")
    raw_df = loader.load_or_create_dataset()
    print(f"\n[Raw Input Dataset] Loaded {len(raw_df)} seller product listings.")
    print(raw_df[["id", "productDisplayName"]].to_string(index=False))

    embedder = MultimodalEmbeddingEngine(use_clip_if_available=False)
    text_embeds, image_embeds = embedder.compute_catalog_embeddings(raw_df, loader.images_dir)

    dedup_engine = UniqueCatalogDeduplicator(raw_df, text_embeds, similarity_threshold=0.85)
    unique_catalog_df, clusters = dedup_engine.create_unique_catalog()

    print("\n--- Output Clean Unique Catalog ---")
    print(f"Raw Listings Count: {len(raw_df)} -> Clean Unique Products Count: {len(unique_catalog_df)}")
    print(unique_catalog_df[["id", "canonical_title", "articleType", "baseColour"]].to_string(index=False))

    print("\n--- Grouped Duplicate Clusters ---")
    for cluster_id, info in clusters.items():
        if info["total_duplicates"] > 1:
            print(f"\nCluster #{cluster_id}: '{info['canonical_title']}' ({info['total_duplicates']} duplicates merged)")
            variants = info.get("seller_variants", info.get("items", []))
            for item in variants:
                seller = item.get("seller", "Seller_A")
                print(f"   - ID {item['id']}: {item['productDisplayName']} (Seller: {seller})")

    os.makedirs("./data/output", exist_ok=True)
    Task2Visualizer.plot_deduplication_summary(
        original_count=len(raw_df),
        unique_count=len(unique_catalog_df),
        clusters=clusters,
        save_path="./data/output/task2_deduplication_summary.png"
    )

    print("\n[OK] Task 2 Execution Completed Successfully!")

if __name__ == "__main__":
    main()
