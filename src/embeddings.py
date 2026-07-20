import os
import sys
import site

# Ensure user site packages are available
user_site = site.getusersitepackages()
if os.path.exists(user_site) and user_site not in sys.path:
    sys.path.insert(0, user_site)

import numpy as np
import pandas as pd
from PIL import Image
from typing import List, Union, Dict, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

class MultimodalEmbeddingEngine:
    """
    Multimodal Embedding Engine using Hugging Face CLIP (openai/clip-vit-base-patch32).
    Includes a fast fallback mode using text TF-IDF + color/category features for offline/lightweight environments.
    """
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", use_clip_if_available: bool = True):
        self.device = "cuda" if TORCH_AVAILABLE and torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.use_clip = use_clip_if_available and TORCH_AVAILABLE
        self.processor = None
        self.model = None
        self.fallback_tfidf = None

        if self.use_clip:
            try:
                from transformers import CLIPProcessor, CLIPModel
                print(f"Loading CLIP model ({self.model_name}) on {self.device}...")
                self.processor = CLIPProcessor.from_pretrained(self.model_name)
                self.model = CLIPModel.from_pretrained(self.model_name).to(self.device)
                self.model.eval()
                print("CLIP Model loaded successfully.")
            except Exception as e:
                print(f"Notice: Could not initialize online CLIP model ({e}). Using feature-embedding engine.")
                self.use_clip = False

    def get_text_embedding(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        Computes L2-normalized text embedding vector(s).
        """
        is_single = isinstance(text, str)
        text_list = [text] if is_single else text

        if self.use_clip and self.model is not None:
            inputs = self.processor(text=text_list, return_tensors="pt", padding=True, truncation=True).to(self.device)
            with torch.no_grad():
                text_features = self.model.get_text_features(**inputs)
                text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
            return text_features.cpu().numpy()
        else:
            if self.fallback_tfidf is None:
                self.fallback_tfidf = TfidfVectorizer(max_features=512)
                feats = self.fallback_tfidf.fit_transform(text_list).toarray()
            else:
                try:
                    feats = self.fallback_tfidf.transform(text_list).toarray()
                except Exception:
                    feats = self.fallback_tfidf.fit_transform(text_list).toarray()

            norms = np.linalg.norm(feats, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return feats / norms

    def get_image_embedding(self, image_input: Union[str, Image.Image, List[Union[str, Image.Image]]]) -> np.ndarray:
        """
        Computes L2-normalized image embedding vector(s).
        """
        if not isinstance(image_input, list):
            image_input = [image_input]

        images = []
        for item in image_input:
            if isinstance(item, str):
                try:
                    images.append(Image.open(item).convert("RGB"))
                except Exception:
                    images.append(Image.new("RGB", (224, 224), color=(128, 128, 128)))
            elif isinstance(item, Image.Image):
                images.append(item.convert("RGB"))

        if self.use_clip and self.model is not None:
            inputs = self.processor(images=images, return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
                image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
            return image_features.cpu().numpy()
        else:
            vectors = []
            for img in images:
                arr = np.array(img.resize((32, 32)))
                mean_rgb = arr.mean(axis=(0, 1))
                std_rgb = arr.std(axis=(0, 1))
                feat = np.concatenate([mean_rgb, std_rgb])
                padded = np.zeros(512)
                padded[:len(feat)] = feat
                norm_val = np.linalg.norm(padded)
                if norm_val > 0:
                    padded = padded / norm_val
                vectors.append(padded)
            return np.array(vectors)

    def compute_catalog_embeddings(self, df: pd.DataFrame, images_dir: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes text and image embedding matrices for an entire product DataFrame catalog.
        """
        text_queries = (
            df["productDisplayName"].fillna('') + " " +
            df["masterCategory"].fillna('') + " " +
            df["subCategory"].fillna('') + " " +
            df["articleType"].fillna('') + " " +
            df["baseColour"].fillna('')
        ).tolist()

        image_paths = [os.path.join(images_dir, fname) for fname in df["filename"]]

        print(f"Computing embeddings for {len(df)} catalog items...")
        text_embeds = self.get_text_embedding(text_queries)
        
        valid_images = []
        for p in image_paths:
            if os.path.exists(p):
                valid_images.append(p)
            else:
                valid_images.append(Image.new("RGB", (224, 224), color=(128, 128, 128)))

        image_embeds = self.get_image_embedding(valid_images)
        return text_embeds, image_embeds
