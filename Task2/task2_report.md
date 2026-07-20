# 📊 Task 2 Report: Unique Product Catalog Creation
**Gen AI Bootcamp Day 2**

---

## 1. Problem Statement
Large e-commerce marketplaces frequently contain duplicate or near-duplicate product listings uploaded by different third-party sellers. For example:
- *Blue Shirt A* (Seller 1)
- *Blue Shirt B* (Seller 2)
- *Blue Shirt C* (Seller 3)
- *Running Shoe A* (Seller 1)
- *Running Shoe B* (Seller 2)

**Goal**: Build an automated system using embeddings to identify duplicate product listings, group similar products together, and produce a clean catalog containing only unique canonical items.

---

## 2. Technical Approach & Methodology

1. **Multimodal / Text Feature Embedding**:
   - Computes L2-normalized embedding vectors for each raw product listing combining title, article type, category, and visual attributes using HuggingFace CLIP (`clip-vit-base-patch32`).
2. **Pairwise Cosine Distance Matrix**:
   - Calculates pairwise cosine similarity matrix $S_{ij} = \cos(\mathbf{e}_i, \mathbf{e}_j)$ and distance $D_{ij} = 1 - S_{ij}$.
3. **Agglomerative Hierarchical Clustering**:
   - Groups listing items into clusters using a threshold similarity $\ge 0.85$ ($D_{ij} \le 0.15$).
4. **Canonical Representative Selection**:
   - Selects the canonical product representation per cluster and normalizes seller title suffixes.

---

## 3. Results & Evaluation

- **Input Raw Seller Listings**: 10 items
- **Clean Unique Catalog Output**: 6 unique items
- **Deduplication Rate**: 40% reduction in catalog redundancy

### Grouped Duplicate Clusters

| Cluster | Canonical Product Title | Seller Listings Merged | Merged Item IDs |
| :---: | :--- | :---: | :--- |
| **0** | **Men's Blue Casual Shirt** | **3** | `2001` (Seller A), `2002` (Seller B), `2003` (Seller C) |
| **1** | **Nike Air Zoom Running Shoe** | **2** | `2004` (Seller A), `2005` (Seller B) |
| **2** | **Formal Black Blazer Suit Jacket** | **2** | `2006` (Seller A), `2007` (Seller B) |

---

## 4. Deliverables
- [`src/catalog_deduplicator.py`](file:///c:/Users/annap/OneDrive/Desktop/Day2/Task2/src/catalog_deduplicator.py): Core clustering & deduplication engine.
- [`task2_solution.ipynb`](file:///c:/Users/annap/OneDrive/Desktop/Day2/Task2/task2_solution.ipynb): Interactive Kaggle notebook for Task 2.
- [`test_pipeline.py`](file:///c:/Users/annap/OneDrive/Desktop/Day2/Task2/test_pipeline.py): Standalone verification script.
