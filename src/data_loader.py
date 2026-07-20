import os
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw
from typing import Tuple, Optional

class ProductDataLoader:
    """
    DataLoader for Fashion Product Intelligence System.
    Loads real Kaggle dataset if available, or generates realistic synthetic fashion catalog data.
    """
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = data_dir
        self.styles_csv = os.path.join(data_dir, "styles.csv")
        self.images_dir = os.path.join(data_dir, "images")
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.images_dir, exist_ok=True)

    def load_or_create_dataset(self, num_samples: int = 50) -> pd.DataFrame:
        """
        Loads dataset from styles.csv if present; otherwise creates synthetic dataset.
        """
        if os.path.exists(self.styles_csv):
            print(f"Loading dataset from {self.styles_csv}...")
            df = pd.read_csv(self.styles_csv, on_bad_lines='skip')
            df = self._sanitize_dataframe(df)
            self._ensure_images_exist(df)
            return df
        
        print("Kaggle styles.csv not found. Generating rich synthetic fashion dataset...")
        return self._generate_synthetic_catalog(num_samples)

    def _sanitize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensures all necessary columns exist and are free of NaNs."""
        required_cols = {
            "id": 1001,
            "productDisplayName": "Fashion Item",
            "masterCategory": "Apparel",
            "subCategory": "Topwear",
            "articleType": "Shirts",
            "baseColour": "Blue",
            "usage": "Casual",
            "gender": "Unisex"
        }
        for col, default_val in required_cols.items():
            if col not in df.columns:
                df[col] = default_val
            else:
                df[col] = df[col].fillna(default_val)

        if "filename" not in df.columns:
            df["filename"] = df["id"].astype(str) + ".jpg"
        else:
            df["filename"] = df["filename"].fillna(df["id"].astype(str) + ".jpg")

        return df

    def _ensure_images_exist(self, df: pd.DataFrame):
        """Generates missing images for dataset entries."""
        for _, row in df.iterrows():
            img_path = os.path.join(self.images_dir, str(row["filename"]))
            if not os.path.exists(img_path):
                img = Image.new("RGB", (224, 224), color=(100, 149, 237))
                img.save(img_path)

    def _generate_synthetic_catalog(self, count: int = 50) -> pd.DataFrame:
        products = [
            {"id": 1001, "productDisplayName": "Nike Air Zoom Running Shoes", "masterCategory": "Footwear", "subCategory": "Shoes", "articleType": "Running Shoes", "baseColour": "Blue", "usage": "Sports", "gender": "Men"},
            {"id": 1002, "productDisplayName": "Puma Breathable Sports Socks (3 Pack)", "masterCategory": "Accessories", "subCategory": "Socks", "articleType": "Sports Socks", "baseColour": "White", "usage": "Sports", "gender": "Unisex"},
            {"id": 1003, "productDisplayName": "Garmin Smart Fitness Watch", "masterCategory": "Accessories", "subCategory": "Watches", "articleType": "Fitness Watch", "baseColour": "Black", "usage": "Sports", "gender": "Unisex"},
            {"id": 1004, "productDisplayName": "Stainless Steel Gym Water Bottle 1L", "masterCategory": "Accessories", "subCategory": "Equipment", "articleType": "Water Bottle", "baseColour": "Silver", "usage": "Sports", "gender": "Unisex"},
            {"id": 1005, "productDisplayName": "Nike Air Zoom Running Shoes - Blue", "masterCategory": "Footwear", "subCategory": "Shoes", "articleType": "Running Shoes", "baseColour": "Blue", "usage": "Sports", "gender": "Men"},
            {"id": 1006, "productDisplayName": "Nike Air Zoom Running Shoes (Edition 2024)", "masterCategory": "Footwear", "subCategory": "Shoes", "articleType": "Running Shoes", "baseColour": "Blue", "usage": "Sports", "gender": "Men"},
            {"id": 1007, "productDisplayName": "Men's Blue Casual Denim Shirt", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Shirts", "baseColour": "Blue", "usage": "Casual", "gender": "Men"},
            {"id": 1008, "productDisplayName": "Slim Fit Blue Oxford Shirt", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Shirts", "baseColour": "Blue", "usage": "Casual", "gender": "Men"},
            {"id": 1009, "productDisplayName": "Classic Blue Checked Cotton Shirt", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Shirts", "baseColour": "Blue", "usage": "Casual", "gender": "Men"},
            {"id": 1010, "productDisplayName": "Levi's 511 Slim Fit Casual Jeans", "masterCategory": "Apparel", "subCategory": "Bottomwear", "articleType": "Jeans", "baseColour": "Dark Blue", "usage": "Casual", "gender": "Men"},
            {"id": 1011, "productDisplayName": "Brown Genuine Leather Belt", "masterCategory": "Accessories", "subCategory": "Belts", "articleType": "Belts", "baseColour": "Brown", "usage": "Casual", "gender": "Men"},
            {"id": 1012, "productDisplayName": "Men's Classic Leather Loafers", "masterCategory": "Footwear", "subCategory": "Shoes", "articleType": "Casual Shoes", "baseColour": "Brown", "usage": "Casual", "gender": "Men"},
            {"id": 1013, "productDisplayName": "Men's Blue Casual Denim Shirt (Seller B)", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Shirts", "baseColour": "Blue", "usage": "Casual", "gender": "Men"},
            {"id": 1014, "productDisplayName": "Formal Black Blazer Suit Jacket", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Blazers", "baseColour": "Black", "usage": "Formal", "gender": "Men"},
            {"id": 1015, "productDisplayName": "Formal Silk Neck Tie - Red Striped", "masterCategory": "Accessories", "subCategory": "Ties", "articleType": "Ties", "baseColour": "Red", "usage": "Formal", "gender": "Men"},
            {"id": 1016, "productDisplayName": "Men's Black Oxfords Formal Shoes", "masterCategory": "Footwear", "subCategory": "Shoes", "articleType": "Formal Shoes", "baseColour": "Black", "usage": "Formal", "gender": "Men"},
            {"id": 1017, "productDisplayName": "Floral Print Summer Sundress", "masterCategory": "Apparel", "subCategory": "Dress", "articleType": "Dresses", "baseColour": "Yellow", "usage": "Casual", "gender": "Women"},
            {"id": 1018, "productDisplayName": "Woven Straw Beach Sun Hat", "masterCategory": "Accessories", "subCategory": "Headwear", "articleType": "Hats", "baseColour": "Beige", "usage": "Casual", "gender": "Women"},
            {"id": 1019, "productDisplayName": "Designer Leather Shoulder Handbag", "masterCategory": "Personal Care", "subCategory": "Bags", "articleType": "Handbags", "baseColour": "Tan", "usage": "Casual", "gender": "Women"},
            {"id": 1020, "productDisplayName": "Women's Strappy Ankle Strap Sandals", "masterCategory": "Footwear", "subCategory": "Flip Flops", "articleType": "Sandals", "baseColour": "Beige", "usage": "Casual", "gender": "Women"}
        ]

        df = pd.DataFrame(products)
        df["filename"] = df["id"].apply(lambda x: f"{x}.jpg")
        df.to_csv(self.styles_csv, index=False)
        self._generate_placeholder_images(df)
        print(f"Dataset ready with {len(df)} products stored at {self.styles_csv}")
        return df

    def _generate_placeholder_images(self, df: pd.DataFrame):
        color_map = {
            "Blue": (41, 128, 185),
            "White": (236, 240, 241),
            "Black": (44, 62, 80),
            "Silver": (189, 195, 199),
            "Dark Blue": (21, 67, 96),
            "Brown": (120, 66, 18),
            "Red": (192, 57, 43),
            "Yellow": (241, 196, 15),
            "Beige": (245, 230, 210),
            "Tan": (210, 140, 70)
        }

        for _, row in df.iterrows():
            img_path = os.path.join(self.images_dir, row["filename"])
            if not os.path.exists(img_path):
                bg_color = color_map.get(row.get("baseColour", "White"), (200, 200, 200))
                img = Image.new("RGB", (224, 224), color=bg_color)
                draw = ImageDraw.Draw(img)
                text = f"{row['articleType']}\n({row['baseColour']})"
                text_color = (255, 255, 255) if sum(bg_color) < 400 else (0, 0, 0)
                draw.text((15, 90), text, fill=text_color)
                img.save(img_path)

class Task2DataLoader(ProductDataLoader):
    """DataLoader specialized for Task 2."""
    def load_or_create_dataset(self, num_samples: int = 10) -> pd.DataFrame:
        return super().load_or_create_dataset(num_samples=num_samples)

class Task3DataLoader(ProductDataLoader):
    """DataLoader specialized for Task 3."""
    def load_or_create_dataset(self, num_samples: int = 10) -> pd.DataFrame:
        return super().load_or_create_dataset(num_samples=num_samples)
