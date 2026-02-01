# 💍 Ring Visual Search System

A **visual search system for jewelry rings** that allows users to upload a ring image and find visually similar rings from a database.  
Built with **Python, Streamlit, OpenCV, FAISS, and Scikit-learn**.  

# Features
- Upload any ring image to find visually similar rings.  
- Supports both **original catalog images** and **augmented images**.  
- Uses **color histogram features**, scaled with PCA and indexed using FAISS for efficient similarity search.  
- Adjustable number of search results (3–12).  
- Clean interactive UI using **Streamlit**.  
- Displays similarity percentage and thumbnails in a responsive grid.  

# Installation
1. **Clone the repository**

```bash
git clone https://github.com/Hafiza-Ghulam-Fatima/Ring-Visual-Search-System.git
cd Ring-Visual-Search-System
```

2. **Install dependencies**

```bash
pip install -r requirements.txt
```

# Usage

## Build or Load Database

* Use `build_database.py` to create the database:

```bash
python build_database.py
```

* This script processes **original catalog images** (`ring_catalog`) and **augmented images** (`ring_augmented`), extracts features, applies PCA, builds a FAISS index, and saves `ring_database_correct.pkl`.

* Example output:

```
✅ Database saved: 2124 images
   Original catalog: 177 images
   Augmented images: 1947 images
   Total: 2124 images
```

## Run the Streamlit App

```bash
streamlit run visual_search_system.py
```

* Click **📂 Load Database** in the sidebar (first time only).
* Upload your query image.
* Click **🔍 Search Similar** to view the most visually similar rings.

# How It Works

* **Feature Extraction**: Extracts 24 color histogram features (8 bins × 3 RGB channels) from each image.
* **Scaling & PCA**: StandardScaler ensures normalized features, PCA reduces feature dimensionality for faster search.
* **Similarity Search**: FAISS performs efficient nearest neighbor search in the feature space.
* **Result Display**: Shows top-K similar rings with similarity scores, color-coded by relevance.


# Future Improvements

This project will continue evolving with new features and improvements over time.


# Author

Hafiza Ghulam Fatima
