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

from src.data_loader import Task3DataLoader
from src.embeddings import MultimodalEmbeddingEngine
from src.reverse_search import ReverseProductSearchEngine
from src.visualization import SearchResultVisualizer

def main():
    print("=== Testing Task 3: Reverse Product Search ===")

    loader = Task3DataLoader(data_dir="./data")
    df = loader.load_or_create_dataset()
    print(f"Loaded catalog containing {len(df)} products.")

    embedder = MultimodalEmbeddingEngine(use_clip_if_available=False)
    text_embeds, image_embeds = embedder.compute_catalog_embeddings(df, loader.images_dir)

    search_engine = ReverseProductSearchEngine(df, text_embeds, embedder)
    
    query = "blue casual shirt"
    print(f"\nInput Query: '{query}'\n")
    search_res = search_engine.search(query, top_k=3)

    print("Output Top Matching Products:")
    items = search_res.get("top_matching_products", search_res) if isinstance(search_res, dict) else search_res
    for item in items:
        print(f"{item['rank']}. {item['productDisplayName']} (Relevance Score: {item['relevance_score']})")

    os.makedirs("./data/output", exist_ok=True)
    visualizer = SearchResultVisualizer(images_dir=loader.images_dir)
    search_payload = search_res if isinstance(search_res, dict) else {"input_query": query, "top_matching_products": items}
    visualizer.visualize_search_results(search_payload, save_path="./data/output/task3_search_results.png")

    print("\n[OK] Task 3 Execution Completed Successfully!")

if __name__ == "__main__":
    main()
