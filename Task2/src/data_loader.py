import os
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw

class Task2DataLoader:
    """
    DataLoader specifically designed for Task 2: Unique Product Catalog Creation.
    Loads real dataset or generates synthetic dataset with seller duplicate variants.
    """
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = data_dir
        self.styles_csv = os.path.join(data_dir, "styles.csv")
        self.images_dir = os.path.join(data_dir, "images")
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.images_dir, exist_ok=True)

    def load_or_create_dataset(self) -> pd.DataFrame:
        """
        Loads dataset from styles.csv if present; otherwise creates dataset with duplicate listings.
        """
        if os.path.exists(self.styles_csv):
            print(f"Loading dataset from {self.styles_csv}...")
            return pd.read_csv(self.styles_csv, on_bad_lines='skip')
        
        print("Generating Task 2 catalog dataset with multi-seller duplicate entries...")
        return self._generate_duplicate_catalog()

    def _generate_duplicate_catalog(self) -> pd.DataFrame:
        """
        Generates dataset containing duplicate/near-duplicate listings as described in Task 2 prompt.
        """
        products = [
            # Group 1: Blue Shirt Duplicates (Uploaded by Seller A, B, C)
            {"id": 2001, "productDisplayName": "Men's Blue Casual Shirt A", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Shirts", "baseColour": "Blue", "seller": "Seller_A"},
            {"id": 2002, "productDisplayName": "Men's Blue Casual Shirt B", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Shirts", "baseColour": "Blue", "seller": "Seller_B"},
            {"id": 2003, "productDisplayName": "Men's Blue Casual Shirt C", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Shirts", "baseColour": "Blue", "seller": "Seller_C"},
            
            # Group 2: Running Shoe Duplicates
            {"id": 2004, "productDisplayName": "Nike Air Zoom Running Shoe A", "masterCategory": "Footwear", "subCategory": "Shoes", "articleType": "Running Shoes", "baseColour": "Blue", "seller": "Seller_A"},
            {"id": 2005, "productDisplayName": "Nike Air Zoom Running Shoe B", "masterCategory": "Footwear", "subCategory": "Shoes", "articleType": "Running Shoes", "baseColour": "Blue", "seller": "Seller_B"},
            
            # Group 3: Black Formal Blazer Duplicates
            {"id": 2006, "productDisplayName": "Formal Black Blazer Suit Jacket A", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Blazers", "baseColour": "Black", "seller": "Seller_A"},
            {"id": 2007, "productDisplayName": "Formal Black Blazer Suit Jacket B", "masterCategory": "Apparel", "subCategory": "Topwear", "articleType": "Blazers", "baseColour": "Black", "seller": "Seller_B"},

            # Group 4: Unique items (No duplicates)
            {"id": 2008, "productDisplayName": "Garmin Smart Fitness Watch", "masterCategory": "Accessories", "subCategory": "Watches", "articleType": "Fitness Watch", "baseColour": "Black", "seller": "Seller_A"},
            {"id": 2009, "productDisplayName": "Brown Genuine Leather Belt", "masterCategory": "Accessories", "subCategory": "Belts", "articleType": "Belts", "baseColour": "Brown", "seller": "Seller_B"},
            {"id": 2010, "productDisplayName": "Floral Print Summer Sundress", "masterCategory": "Apparel", "subCategory": "Dress", "articleType": "Dresses", "baseColour": "Yellow", "seller": "Seller_C"}
        ]

        df = pd.DataFrame(products)
        df["filename"] = df["id"].apply(lambda x: f"{x}.jpg")
        df.to_csv(self.styles_csv, index=False)
        self._generate_placeholder_images(df)
        print(f"Task 2 dataset ready with {len(df)} seller listings stored at {self.styles_csv}")
        return df

    def _generate_placeholder_images(self, df: pd.DataFrame):
        color_map = {
            "Blue": (41, 128, 185),
            "Black": (44, 62, 80),
            "Brown": (120, 66, 18),
            "Yellow": (241, 196, 15)
        }
        for _, row in df.iterrows():
            img_path = os.path.join(self.images_dir, row["filename"])
            if not os.path.exists(img_path):
                bg = color_map.get(row.get("baseColour", "Blue"), (180, 180, 180))
                img = Image.new("RGB", (224, 224), color=bg)
                img.save(img_path)
