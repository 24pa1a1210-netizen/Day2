# 🏆 AI Product Intelligence System - Master Submission Report
**Gen AI Bootcamp Day 2 Homework Challenge**

---

## Executive Overview
This report presents the technical design, mathematical foundation, and implementation results for the **AI Product Intelligence System** challenge.

- **Task 1: Smart Product Recommendation Engine** (Complementary Product Recommendations)
- **Task 2: Unique Product Catalog Creation** (Embedding Catalog Deduplication)
- **Task 3: Reverse Product Search** (Multimodal Text-to-Product Search)

---

## 🎯 Task 1: Smart Product Recommendation Engine

### 1. Problem Statement
E-commerce visual search systems often recommend products that are visually similar to the input item (e.g. searching for a *Running Shoe* returns *other Running Shoes*). However, real-world platforms recommend **complementary products** that are commonly purchased together (e.g., Running Shoe $\rightarrow$ Sports Socks, Fitness Watch, Water Bottle).

### 2. Solution Architecture
1. **Category Affinity Matrix**: Defines e-commerce category co-occurrence weights $W_{\text{category}}$ (e.g. Footwear $\leftrightarrow$ Socks/Watches, Shirts $\leftrightarrow$ Jeans/Belts).
2. **Multimodal Style Alignment**: Uses CLIP embeddings to select items within target complementary categories that match the anchor product's aesthetic and color scheme.
3. **Natural Language Explanation Generator**: Provides clear human explanations for why each item was recommended.

### 3. Execution Results (Running Shoe Example)
- **Input Product**: `Nike Air Zoom Running Shoes` (*Footwear / Running Shoes / Blue*)
- **Top Complementary Recommendations**:
  1. **Puma Breathable Sports Socks (3 Pack)** (Score: `0.9570`)  
     *Reasoning*: Recommended because Puma Breathable Sports Socks is a complementary match for Nike Air Zoom Running Shoes. Protects feet and absorbs moisture during running/sports activity.
  2. **Garmin Smart Fitness Watch** (Score: `0.9304`)  
     *Reasoning*: Tracks workout metrics, heart rate, and distance for runners.
  3. **Stainless Steel Gym Water Bottle 1L** (Score: `0.8986`)  
     *Reasoning*: Essential hydration accessory for workouts and running sessions.

---

## 🛍️ Task 2: Unique Product Catalog Creation

### 1. Problem Statement
Large online marketplaces contain duplicate or near-duplicate product listings uploaded by different third-party sellers (e.g., *Blue Shirt A*, *Blue Shirt B*, *Blue Shirt C*, *Running Shoe A*, *Running Shoe B*).

### 2. Solution Architecture
1. **Embedding Feature Extraction**: Computes joint text and visual attribute vector $\mathbf{e}_i$ for each listing.
2. **Agglomerative Hierarchical Clustering**: Computes pairwise cosine distance $D_{ij} = 1 - \cos(\mathbf{e}_i, \mathbf{e}_j)$ and clusters items with similarity $\ge 0.85$.
3. **Canonical Product Selection**: Selects a clean canonical title representation for each cluster.

### 3. Execution Results
- **Raw Seller Listings**: 10 listings
- **Clean Unique Catalog**: 6 unique products
- **Merged Groups**:
  - Cluster #0: *Formal Black Blazer Suit Jacket* (2 seller listings merged)
  - Cluster #1: *Nike Air Zoom Running Shoe* (2 seller listings merged)
  - Cluster #4: *Men's Blue Casual Shirt* (3 seller listings merged)

---

## 🔍 Task 3: Reverse Product Search

### 1. Problem Statement
Allows users to perform text-based semantic search across product visual catalogs using free-form text descriptions instead of image uploads.

### 2. Solution Architecture
1. **CLIP Multimodal Text Encoder**: Encodes query string $q$ into the joint multimodal embedding space $\mathbf{v}_q$.
2. **Cosine Similarity Vector Retrieval**: Computes similarity scores against catalog item vectors and ranks top $K$ items.

### 3. Execution Results
- **Input Query**: `"blue casual shirt"`
- **Top Matching Results**:
  1. **Men's Blue Casual Shirt** (Relevance Score: `0.7237`)
  2. **Blue Checked Shirt** (Relevance Score: `0.4575`)
  3. **Slim Fit Blue Shirt** (Relevance Score: `0.4127`)

---

## 📁 Repository & Submission Structure

```
Day2/
├── Task1/                  # Task 1 code, data & notebook
├── Task2/                  # Task 2 code, data & notebook
├── Task3/                  # Task 3 code, data & notebook
├── master_submission.ipynb # Master Kaggle Notebook combining all 3 tasks
├── submission_report.md    # Master submission report
└── submission.zip          # Submission Zip archive
```
