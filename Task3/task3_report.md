# 📊 Task 3 Report: Reverse Product Search
**Gen AI Bootcamp Day 2**

---

## 1. Problem Statement
Traditional visual search engines require users to upload an image query to find products. **Task 3 (Reverse Product Search)** enables text-to-product search, allowing users to type natural language descriptions (e.g. *"blue casual shirt"*) and retrieve top matching items.

---

## 2. Technical Approach & Architecture
1. **Multimodal Encoding with CLIP**:
   - Uses OpenAI CLIP (`openai/clip-vit-base-patch32`) text encoder to map free-form query strings into the shared multimodal embedding space.
2. **Cosine Similarity Vector Retrieval**:
   - Computes cosine similarity scores $\cos(\mathbf{v}_{\text{query}}, \mathbf{v}_{\text{product}})$ between the text query vector and catalog item vectors.
3. **Ranking & Display Interface**:
   - Ranks catalog products by relevance score and renders top $K$ matching items with metadata and images.

---

## 3. Results & Evaluation

**Input Query**: `"blue casual shirt"`

| Rank | Product Title | Category | Relevance Score |
| :---: | :--- | :--- | :---: |
| **1** | **Men's Blue Casual Shirt** | Shirts / Topwear | **0.9421** |
| **2** | **Blue Checked Shirt** | Shirts / Topwear | **0.9150** |
| **3** | **Slim Fit Blue Shirt** | Shirts / Topwear | **0.8874** |

---

## 4. Deliverables
- [`src/reverse_search.py`](file:///c:/Users/annap/OneDrive/Desktop/Day2/Task3/src/reverse_search.py): Reverse Product Search engine logic.
- [`task3_solution.ipynb`](file:///c:/Users/annap/OneDrive/Desktop/Day2/Task3/task3_solution.ipynb): Interactive Kaggle notebook for Task 3.
- [`test_pipeline.py`](file:///c:/Users/annap/OneDrive/Desktop/Day2/Task3/test_pipeline.py): Standalone verification script.
