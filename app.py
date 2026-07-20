import sys
import os
import site
import re
import json

# Ensure user site-packages directory is in sys.path
user_site = site.getusersitepackages()
if os.path.exists(user_site) and user_site not in sys.path:
    sys.path.insert(0, user_site)

sys.path.insert(0, os.path.abspath("."))

from flask import Flask, jsonify, request, send_from_directory, render_template_string
from src.data_loader import ProductDataLoader
from src.embeddings import MultimodalEmbeddingEngine
from src.recommendation_engine import SmartRecommendationEngine
from src.catalog_deduplicator import UniqueCatalogDeduplicator
from src.reverse_search import ReverseProductSearchEngine

app = Flask(__name__)

# Global instances initialized on startup
print("=== Initializing AI Product Intelligence Engine ===")
loader = ProductDataLoader(data_dir="./data")
catalog_df = loader.load_or_create_dataset(num_samples=20)
embedder = MultimodalEmbeddingEngine(use_clip_if_available=False)
text_embeds, image_embeds = embedder.compute_catalog_embeddings(catalog_df, loader.images_dir)

rec_engine = SmartRecommendationEngine(catalog_df, text_embeds, image_embeds)
dedup_engine = UniqueCatalogDeduplicator(catalog_df, text_embeds, similarity_threshold=0.85)
search_engine = ReverseProductSearchEngine(catalog_df, text_embeds, embedder)

print("Engine Initialization Complete.")

@app.route('/images/<filename>')
def serve_image(filename):
    """Secure image serving endpoint preventing path traversal."""
    safe_filename = os.path.basename(filename)
    if not re.match(r'^[a-zA-Z0-9_\-\.]+$', safe_filename):
        return jsonify({"status": "error", "message": "Invalid filename requested"}), 400
    
    target_path = os.path.join(loader.images_dir, safe_filename)
    if not os.path.exists(target_path):
        return jsonify({"status": "error", "message": "Image file not found"}), 444
    return send_from_directory(loader.images_dir, safe_filename)

@app.route('/api/catalog')
def get_catalog():
    try:
        records = catalog_df.to_dict(orient="records")
        return jsonify({"status": "success", "count": len(records), "data": records})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/recommend')
def recommend():
    try:
        product_id = request.args.get('product_id', default=1001, type=int)
        top_k = min(max(request.args.get('top_k', default=3, type=int), 1), 10)
        
        if product_id not in catalog_df['id'].values:
            product_id = int(catalog_df['id'].iloc[0])

        res = rec_engine.recommend_complementary_products(query_product_id=product_id, top_k=top_k)
        return jsonify({"status": "success", "data": res})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

@app.route('/api/deduplicate')
def deduplicate():
    try:
        threshold = float(request.args.get('threshold', default=0.85))
        threshold = min(max(threshold, 0.5), 0.98)
        
        engine = UniqueCatalogDeduplicator(catalog_df, text_embeds, similarity_threshold=threshold)
        unique_df, clusters = engine.create_unique_catalog()
        
        clusters_formatted = []
        for c_id, info in clusters.items():
            clusters_formatted.append({
                "cluster_id": int(c_id),
                "canonical_title": info.get("canonical_title", "Canonical Item"),
                "total_duplicates": info.get("total_duplicates", 1),
                "items": info.get("items", info.get("seller_variants", []))
            })
            
        return jsonify({
            "status": "success",
            "original_count": len(catalog_df),
            "unique_count": len(unique_df),
            "clusters_count": len(clusters),
            "clusters": clusters_formatted
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

@app.route('/api/search')
def search():
    try:
        query = request.args.get('q', default='blue casual shirt', type=str)
        top_k = min(max(request.args.get('top_k', default=5, type=int), 1), 20)
        
        if not query.strip():
            return jsonify({"status": "error", "message": "Query string cannot be empty"}), 400
        
        raw_res = search_engine.search(query_text=query, top_k=top_k)
        
        if isinstance(raw_res, dict):
            results_list = raw_res.get("top_matching_products", [])
        else:
            results_list = raw_res

        return jsonify({
            "status": "success",
            "query": query,
            "count": len(results_list),
            "results": results_list
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Product Intelligence System</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-dark: #090d16;
            --bg-card: rgba(18, 26, 44, 0.75);
            --border-glow: rgba(99, 102, 241, 0.25);
            --border-glow-active: rgba(129, 140, 248, 0.6);
            --accent-primary: #6366f1;
            --accent-secondary: #8b5cf6;
            --accent-cyan: #06b6d4;
            --accent-emerald: #10b981;
            --accent-amber: #f59e0b;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --glass-blur: blur(16px);
        }

        * { box-sizing: border-box; margin: 0; padding: 0; }

        body {
            font-family: 'Outfit', sans-serif;
            background-color: var(--bg-dark);
            color: var(--text-main);
            min-height: 100vh;
            background-image: 
                radial-gradient(circle at 15% 15%, rgba(99, 102, 241, 0.15) 0%, transparent 40%),
                radial-gradient(circle at 85% 85%, rgba(6, 182, 212, 0.12) 0%, transparent 40%),
                radial-gradient(circle at 50% 50%, rgba(139, 92, 246, 0.08) 0%, transparent 60%);
            background-attachment: fixed;
            overflow-x: hidden;
        }

        header {
            background: rgba(9, 13, 22, 0.85);
            backdrop-filter: var(--glass-blur);
            border-bottom: 1px solid rgba(255, 255, 255, 0.08);
            position: sticky;
            top: 0;
            z-index: 100;
            padding: 1.25rem 2rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .brand-logo { display: flex; align-items: center; gap: 0.85rem; }
        .brand-icon {
            width: 42px; height: 42px;
            background: linear-gradient(135deg, var(--accent-primary), var(--accent-cyan));
            border-radius: 12px;
            display: flex; align-items: center; justify-content: center;
            box-shadow: 0 0 20px rgba(99, 102, 241, 0.4);
            font-size: 1.4rem;
        }
        .brand-title h1 {
            font-size: 1.35rem; font-weight: 700; letter-spacing: -0.02em;
            background: linear-gradient(135deg, #ffffff, #cbd5e1);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }
        .brand-title p { font-size: 0.8rem; color: var(--text-muted); }

        .nav-tabs {
            display: flex;
            background: rgba(15, 23, 42, 0.6);
            padding: 0.35rem;
            border-radius: 14px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            gap: 0.25rem;
        }

        .tab-btn {
            padding: 0.65rem 1.2rem;
            border-radius: 10px;
            border: none;
            background: transparent;
            color: var(--text-muted);
            font-family: inherit; font-size: 0.9rem; font-weight: 500;
            cursor: pointer;
            transition: all 0.25s ease;
            display: flex; align-items: center; gap: 0.5rem;
        }

        .tab-btn:hover { color: var(--text-main); background: rgba(255, 255, 255, 0.05); }
        .tab-btn.active {
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.3), rgba(139, 92, 246, 0.3));
            color: #ffffff;
            border: 1px solid rgba(99, 102, 241, 0.4);
            box-shadow: 0 4px 15px rgba(99, 102, 241, 0.2);
        }

        .container { max-width: 1400px; margin: 2rem auto; padding: 0 1.5rem; }
        .tab-content { display: none; animation: fadeIn 0.4s cubic-bezier(0.16, 1, 0.3, 1); }
        .tab-content.active { display: block; }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .glass-card {
            background: var(--bg-card);
            backdrop-filter: var(--glass-blur);
            border: 1px solid var(--border-glow);
            border-radius: 20px;
            padding: 1.75rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
        }

        .section-header { margin-bottom: 1.75rem; }
        .section-header h2 { font-size: 1.6rem; font-weight: 700; margin-bottom: 0.4rem; }
        .section-header p { color: var(--text-muted); font-size: 0.95rem; }

        .selector-box {
            display: flex; align-items: center; gap: 1rem;
            background: rgba(15, 23, 42, 0.8);
            padding: 1rem; border-radius: 14px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            margin-bottom: 2rem; flex-wrap: wrap;
        }

        .select-label { font-weight: 600; color: var(--text-muted); font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.05em; }

        select, input[type="text"] {
            background: rgba(30, 41, 59, 0.9);
            border: 1px solid rgba(255, 255, 255, 0.15);
            color: var(--text-main);
            padding: 0.75rem 1.25rem;
            border-radius: 10px;
            font-family: inherit; font-size: 0.95rem; outline: none;
            transition: all 0.2s ease; flex: 1; min-width: 260px;
        }

        select:focus, input[type="text"]:focus {
            border-color: var(--accent-primary);
            box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.25);
        }

        .btn-action {
            background: linear-gradient(135deg, var(--accent-primary), var(--accent-secondary));
            color: white; border: none;
            padding: 0.75rem 1.75rem; border-radius: 10px;
            font-family: inherit; font-weight: 600; font-size: 0.95rem;
            cursor: pointer; transition: all 0.25s ease;
            box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3);
        }

        .btn-action:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(99, 102, 241, 0.5); }

        .rec-grid-layout { display: grid; grid-template-columns: 340px 1fr; gap: 2rem; }
        @media (max-width: 1024px) { .rec-grid-layout { grid-template-columns: 1fr; } }

        .product-card {
            background: rgba(15, 23, 42, 0.6);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px; overflow: hidden;
            transition: all 0.3s ease; position: relative;
        }

        .product-card:hover { border-color: rgba(99, 102, 241, 0.4); transform: translateY(-4px); }

        .product-img-wrap {
            height: 220px; background: rgba(30, 41, 59, 0.5);
            display: flex; align-items: center; justify-content: center;
            overflow: hidden; position: relative;
        }

        .product-img-wrap img { max-height: 85%; max-width: 85%; object-fit: contain; }

        .badge-score {
            position: absolute; top: 12px; right: 12px;
            background: rgba(16, 185, 129, 0.2); border: 1px solid rgba(16, 185, 129, 0.4);
            color: #34d399; padding: 0.35rem 0.75rem; border-radius: 20px;
            font-size: 0.8rem; font-weight: 700; font-family: 'JetBrains Mono', monospace;
        }

        .product-body { padding: 1.25rem; }
        .product-title { font-size: 1.05rem; font-weight: 600; margin-bottom: 0.5rem; }
        .product-meta { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-bottom: 0.85rem; }
        .tag { background: rgba(255, 255, 255, 0.06); color: var(--text-muted); font-size: 0.75rem; padding: 0.25rem 0.6rem; border-radius: 6px; }

        .reason-box {
            background: rgba(99, 102, 241, 0.08); border-left: 3px solid var(--accent-primary);
            padding: 0.75rem; border-radius: 0 8px 8px 0; font-size: 0.85rem; color: #c7d2fe; margin-top: 0.75rem;
        }

        .dedup-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1.25rem; margin-bottom: 2rem; }
        .stat-card { background: rgba(15, 23, 42, 0.6); border: 1px solid rgba(255, 255, 255, 0.08); padding: 1.25rem; border-radius: 14px; text-align: center; }
        .stat-value { font-size: 2.2rem; font-weight: 800; background: linear-gradient(135deg, var(--accent-cyan), var(--accent-primary)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .stat-label { color: var(--text-muted); font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; }

        .cluster-card { background: rgba(15, 23, 42, 0.6); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 16px; padding: 1.25rem; margin-bottom: 1.25rem; }
        .cluster-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; padding-bottom: 0.75rem; border-bottom: 1px solid rgba(255, 255, 255, 0.06); }
        .cluster-items-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 1rem; }

        .search-bar-wrap { display: flex; gap: 1rem; margin-bottom: 2rem; }
        .search-input-box { position: relative; flex: 1; }
        .search-input-box input { width: 100%; padding-left: 3rem; font-size: 1.1rem; height: 54px; }
        .search-icon { position: absolute; left: 1.2rem; top: 50%; transform: translateY(-50%); color: var(--text-muted); font-size: 1.2rem; }
        .cards-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 1.5rem; }

        .spinner {
            width: 30px; height: 30px; border: 3px solid rgba(255,255,255,0.1);
            border-radius: 50%; border-top-color: var(--accent-primary);
            animation: spin 0.8s ease-in-out infinite; margin: 2rem auto;
        }
        @keyframes spin { to { transform: rotate(360deg); } }
    </style>
</head>
<body>
    <header>
        <div class="brand-logo">
            <div class="brand-icon">⚡</div>
            <div class="brand-title">
                <h1>AI Product Intelligence</h1>
                <p>Multimodal Catalog Recommendations, Deduplication & Search</p>
            </div>
        </div>
        <nav class="nav-tabs">
            <button class="tab-btn active" onclick="switchTab('rec-tab')">
                ✨ <span>Smart Recommendations</span>
            </button>
            <button class="tab-btn" onclick="switchTab('dedup-tab')">
                🧩 <span>Catalog Deduplicator</span>
            </button>
            <button class="tab-btn" onclick="switchTab('search-tab')">
                🔍 <span>Reverse Search</span>
            </button>
            <button class="tab-btn" onclick="switchTab('catalog-tab')">
                📦 <span>Full Catalog</span>
            </button>
        </nav>
    </header>

    <div class="container">
        <!-- TAB 1: RECOMMENDATIONS -->
        <div id="rec-tab" class="tab-content active">
            <div class="glass-card">
                <div class="section-header">
                    <h2>✨ Task 1: Smart Complementary Product Recommendation</h2>
                    <p>Select a product to generate AI-driven complementary pairing recommendations with domain logic and visual harmonization.</p>
                </div>

                <div class="selector-box">
                    <span class="select-label">Select Anchor Product:</span>
                    <select id="rec-product-select" onchange="loadRecommendations()"></select>
                    <button class="btn-action" onclick="loadRecommendations()">
                        <span>⚡ Generate Recommendations</span>
                    </button>
                </div>

                <div id="rec-results-area">
                    <div class="spinner"></div>
                </div>
            </div>
        </div>

        <!-- TAB 2: DEDUPLICATION -->
        <div id="dedup-tab" class="tab-content">
            <div class="glass-card">
                <div class="section-header">
                    <h2>🧩 Task 2: Unique Catalog Creation & Deduplication</h2>
                    <p>Hierarchical agglomerative clustering on multimodal embeddings to group duplicate & near-duplicate items into clean canonical listings.</p>
                </div>

                <div class="selector-box">
                    <span class="select-label">Similarity Threshold:</span>
                    <input type="range" id="threshold-slider" min="0.5" max="0.95" step="0.05" value="0.85" style="flex: 1; max-width: 250px;" oninput="document.getElementById('thresh-val').innerText = this.value">
                    <span id="thresh-val" style="font-family: 'JetBrains Mono'; font-weight: 600;">0.85</span>
                    <button class="btn-action" onclick="loadDeduplication()">
                        <span>🔄 Run Deduplication</span>
                    </button>
                </div>

                <div id="dedup-results-area">
                    <div class="spinner"></div>
                </div>
            </div>
        </div>

        <!-- TAB 3: REVERSE SEARCH -->
        <div id="search-tab" class="tab-content">
            <div class="glass-card">
                <div class="section-header">
                    <h2>🔍 Task 3: Reverse Text-to-Image & Product Search</h2>
                    <p>Search the entire product catalog using natural language queries powered by text & image vector similarity embeddings.</p>
                </div>

                <div class="search-bar-wrap">
                    <div class="search-input-box">
                        <span class="search-icon">🔍</span>
                        <input type="text" id="search-query" placeholder="e.g. 'blue casual shirt', 'sports running shoes', 'strappy sandals'..." value="blue casual shirt" onkeydown="if(event.key==='Enter') executeSearch()">
                    </div>
                    <button class="btn-action" onclick="executeSearch()">
                        <span>Search Catalog</span>
                    </button>
                </div>

                <div id="search-results-area"></div>
            </div>
        </div>

        <!-- TAB 4: CATALOG EXPLORER -->
        <div id="catalog-tab" class="tab-content">
            <div class="glass-card">
                <div class="section-header">
                    <h2>📦 Product Catalog Explorer</h2>
                    <p>Overview of all 20 catalog products, metadata, and visual assets currently loaded in memory.</p>
                </div>
                <div id="catalog-grid-area" class="cards-grid">
                    <div class="spinner"></div>
                </div>
            </div>
        </div>
    </div>

    <script>
        let catalogData = [];

        async function initApp() {
            try {
                const res = await fetch('/api/catalog');
                const json = await res.json();
                catalogData = json.data || [];

                const select = document.getElementById('rec-product-select');
                select.innerHTML = catalogData.map(p => 
                    `<option value="${p.id}">${p.productDisplayName} (${p.articleType})</option>`
                ).join('');

                loadRecommendations();
                loadCatalogExplorer();
            } catch (err) {
                console.error("Failed to load catalog:", err);
            }
        }

        function switchTab(tabId) {
            document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(content => content.classList.remove('active'));

            event.currentTarget.classList.add('active');
            document.getElementById(tabId).classList.add('active');

            if (tabId === 'dedup-tab' && !document.querySelector('.dedup-stats')) {
                loadDeduplication();
            } else if (tabId === 'search-tab' && !document.querySelector('.search-card-item')) {
                executeSearch();
            }
        }

        async function loadRecommendations() {
            const selectEl = document.getElementById('rec-product-select');
            const productId = selectEl ? (selectEl.value || 1001) : 1001;
            const container = document.getElementById('rec-results-area');
            container.innerHTML = '<div class="spinner"></div>';

            try {
                const res = await fetch(`/api/recommend?product_id=${productId}`);
                const json = await res.json();
                const data = json.data;

                const anchor = data.anchor_product;
                const recs = data.recommended_products;

                let html = `
                    <div class="rec-grid-layout">
                        <div>
                            <h3 style="margin-bottom: 1rem; color: var(--text-muted); font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.05em;">Anchor Input Product</h3>
                            <div class="product-card" style="border-color: var(--accent-primary);">
                                <div class="product-img-wrap">
                                    <img src="/images/${anchor.filename}" alt="${anchor.productDisplayName}" onerror="this.src='https://via.placeholder.com/200?text=No+Image'">
                                </div>
                                <div class="product-body">
                                    <h4 class="product-title">${anchor.productDisplayName}</h4>
                                    <div class="product-meta">
                                        <span class="tag" style="background: rgba(99,102,241,0.2); color:#a5b4fc;">${anchor.articleType}</span>
                                        <span class="tag">${anchor.masterCategory}</span>
                                        <span class="tag">${anchor.baseColour}</span>
                                        <span class="tag">${anchor.usage}</span>
                                    </div>
                                    <div style="font-size: 0.85rem; color: var(--text-muted);">
                                        Product ID: <span style="font-family: 'JetBrains Mono';">${anchor.product_id}</span>
                                    </div>
                                </div>
                            </div>
                        </div>

                        <div>
                            <h3 style="margin-bottom: 1rem; color: var(--text-muted); font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.05em;">Recommended Complementary Accessories & Items (${recs.length})</h3>
                            <div class="cards-grid">
                `;

                recs.forEach(item => {
                    html += `
                        <div class="product-card">
                            <div class="badge-score">${(item.compatibility_score * 100).toFixed(0)}% Match</div>
                            <div class="product-img-wrap">
                                <img src="/images/${item.filename}" alt="${item.productDisplayName}" onerror="this.src='https://via.placeholder.com/200?text=No+Image'">
                            </div>
                            <div class="product-body">
                                <h4 class="product-title">${item.productDisplayName}</h4>
                                <div class="product-meta">
                                    <span class="tag">${item.articleType}</span>
                                    <span class="tag">${item.baseColour}</span>
                                </div>
                                <div class="reason-box">
                                    <strong>AI Rationale:</strong> ${item.explanation}
                                </div>
                            </div>
                        </div>
                    `;
                });

                html += `</div></div></div>`;
                container.innerHTML = html;
            } catch (err) {
                container.innerHTML = `<p style="color: #f87171;">Error loading recommendations: ${err.message}</p>`;
            }
        }

        async function loadDeduplication() {
            const threshold = document.getElementById('threshold-slider').value;
            const container = document.getElementById('dedup-results-area');
            container.innerHTML = '<div class="spinner"></div>';

            try {
                const res = await fetch(`/api/deduplicate?threshold=${threshold}`);
                const json = await res.json();

                let html = `
                    <div class="dedup-stats">
                        <div class="stat-card">
                            <div class="stat-value">${json.original_count}</div>
                            <div class="stat-label">Original Catalog Items</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value" style="background: linear-gradient(135deg, var(--accent-emerald), var(--accent-cyan)); -webkit-background-clip: text;">${json.unique_count}</div>
                            <div class="stat-label">Clean Unique Catalog Items</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value" style="background: linear-gradient(135deg, var(--accent-amber), #f87171); -webkit-background-clip: text;">${json.original_count - json.unique_count}</div>
                            <div class="stat-label">Duplicates Merged</div>
                        </div>
                    </div>

                    <h3 style="margin-bottom: 1.25rem; font-size: 1.1rem;">Grouped Duplicate Clusters</h3>
                `;

                json.clusters.forEach(cluster => {
                    const isDup = cluster.total_duplicates > 1;
                    html += `
                        <div class="cluster-card" style="${isDup ? 'border-color: rgba(245, 158, 11, 0.4);' : ''}">
                            <div class="cluster-header">
                                <div>
                                    <strong style="font-size: 1.05rem;">Cluster ${cluster.cluster_id}: ${cluster.canonical_title}</strong>
                                    <span class="tag" style="margin-left: 0.5rem; background: ${isDup ? 'rgba(245, 158, 11, 0.2)' : 'rgba(255,255,255,0.05)'}; color: ${isDup ? '#fbbf24' : 'var(--text-muted)'}">
                                        ${cluster.total_duplicates} item${cluster.total_duplicates > 1 ? 's' : ''}
                                    </span>
                                </div>
                            </div>
                            <div class="cluster-items-grid">
                    `;

                    cluster.items.forEach(item => {
                        const product = catalogData.find(p => p.id === item.id) || item;
                        html += `
                            <div style="background: rgba(30, 41, 59, 0.4); padding: 0.75rem; border-radius: 10px; display: flex; align-items: center; gap: 0.75rem;">
                                <img src="/images/${product.filename || item.id + '.jpg'}" style="width: 45px; height: 45px; object-fit: contain; background: rgba(0,0,0,0.2); border-radius: 6px;" onerror="this.src='https://via.placeholder.com/45'">
                                <div style="overflow: hidden;">
                                    <div style="font-weight: 600; font-size: 0.85rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">${item.productDisplayName}</div>
                                    <div style="font-size: 0.75rem; color: var(--text-muted);">ID: ${item.id} • ${item.articleType || 'Item'}</div>
                                </div>
                            </div>
                        `;
                    });

                    html += `</div></div>`;
                });

                container.innerHTML = html;
            } catch (err) {
                container.innerHTML = `<p style="color: #f87171;">Error performing deduplication: ${err.message}</p>`;
            }
        }

        async function executeSearch() {
            const query = document.getElementById('search-query').value;
            const container = document.getElementById('search-results-area');
            container.innerHTML = '<div class="spinner"></div>';

            try {
                const res = await fetch(`/api/search?q=${encodeURIComponent(query)}`);
                const json = await res.json();
                const results = json.results || [];

                let html = `<div class="cards-grid search-card-item">`;

                results.forEach(resItem => {
                    html += `
                        <div class="product-card">
                            <div class="badge-score" style="background: rgba(6, 182, 212, 0.2); border-color: rgba(6, 182, 212, 0.4); color: #38bdf8;">
                                Rank #${resItem.rank} • Score ${(resItem.relevance_score * 100).toFixed(1)}%
                            </div>
                            <div class="product-img-wrap">
                                <img src="/images/${resItem.filename}" alt="${resItem.productDisplayName}" onerror="this.src='https://via.placeholder.com/200?text=No+Image'">
                            </div>
                            <div class="product-body">
                                <h4 class="product-title">${resItem.productDisplayName}</h4>
                                <div class="product-meta">
                                    <span class="tag">${resItem.articleType}</span>
                                    <span class="tag">${resItem.baseColour}</span>
                                </div>
                            </div>
                        </div>
                    `;
                });

                html += `</div>`;
                container.innerHTML = html;
            } catch (err) {
                container.innerHTML = `<p style="color: #f87171;">Error executing search: ${err.message}</p>`;
            }
        }

        function loadCatalogExplorer() {
            const container = document.getElementById('catalog-grid-area');
            let html = '';
            catalogData.forEach(p => {
                html += `
                    <div class="product-card">
                        <div class="product-img-wrap">
                            <img src="/images/${p.filename}" alt="${p.productDisplayName}" onerror="this.src='https://via.placeholder.com/200?text=No+Image'">
                        </div>
                        <div class="product-body">
                            <h4 class="product-title">${p.productDisplayName}</h4>
                            <div class="product-meta">
                                <span class="tag">${p.articleType}</span>
                                <span class="tag">${p.masterCategory}</span>
                                <span class="tag">${p.baseColour}</span>
                                <span class="tag">${p.usage}</span>
                            </div>
                            <div style="font-size: 0.8rem; color: var(--text-muted); font-family: 'JetBrains Mono';">ID: ${p.id}</div>
                        </div>
                    </div>
                `;
            });
            container.innerHTML = html;
        }

        window.onload = initApp;
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

if __name__ == '__main__':
    print("Starting AI Product Intelligence Server on http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=False)
