import streamlit as st
import os
import pickle
import numpy as np
from PIL import Image
import cv2
import faiss
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ========== FEATURE EXTRACTION ==========
def extract_features(img_path, bins=8):
    """Extract 24 color histogram features (8 bins × 3 channels)"""
    try:
        img = cv2.imread(img_path)
        if img is None:
            return np.zeros(bins * 3)
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (200, 200))  # Standardize
        
        # Histograms for RGB channels
        hist_r = cv2.calcHist([img], [0], None, [bins], [0, 256]).flatten()
        hist_g = cv2.calcHist([img], [1], None, [bins], [0, 256]).flatten()
        hist_b = cv2.calcHist([img], [2], None, [bins], [0, 256]).flatten()
        
        # Combine and normalize
        features = np.concatenate([hist_r, hist_g, hist_b])
        features = features / (features.sum() + 1e-7)
        
        return features
    except:
        return np.zeros(bins * 3)

# ========== DATABASE ==========
class RingDatabase:
    def __init__(self):
        self.scaler = None
        self.pca = None
        self.index = None
        self.image_paths = []
        self.feature_dim = 24  # 8 bins × 3 channels
        
    def load_database(self):
        """Load pre-built database"""
        db_file = 'ring_database_correct.pkl'
        
        if not os.path.exists(db_file):
            return False
        
        try:
            with open(db_file, 'rb') as f:
                data = pickle.load(f)
            
            self.scaler = data['scaler']
            self.pca = data['pca']
            
            if data['index'] is not None:
                self.index = faiss.deserialize_index(data['index'])
            
            self.image_paths = data['image_paths']
            self.feature_dim = data.get('feature_dimension', 24)
            
            return True
        except:
            return False
    
    def search_similar(self, query_image_path, top_k=9):
        """Search for similar rings"""
        if self.index is None:
            return []
        
        # Extract query features
        query_features = extract_features(query_image_path)
        
        # Ensure correct dimension
        if len(query_features) != self.feature_dim:
            # Adjust if needed
            if len(query_features) > self.feature_dim:
                query_features = query_features[:self.feature_dim]
            else:
                query_features = np.pad(query_features, 
                                      (0, self.feature_dim - len(query_features)))
        
        # Transform
        query_scaled = self.scaler.transform(query_features.reshape(1, -1))
        query_pca = self.pca.transform(query_scaled)
        
        # Search
        distances, indices = self.index.search(query_pca.astype('float32'), top_k)
        
        # Prepare results
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.image_paths):
                path = self.image_paths[idx]
                
                # Calculate similarity (0 to 1)
                distance = distances[0][i]
                similarity = 1.0 / (1.0 + distance)
                similarity = max(0.3, min(0.99, similarity * 0.7 + 0.3))  # Scale to 30-99%
                
                results.append({
                    'path': path,
                    'similarity': float(similarity),
                    'filename': os.path.basename(path),
                    'rank': i + 1
                })
        
        return results

# ========== STREAMLIT APP ==========
def main():
    st.set_page_config(
        page_title="Ring Visual Search",
        page_icon="💍",
        layout="wide"
    )
    
    st.title("💍 Jewelry Visual Search System")
    st.markdown("Upload any ring image to find similar designs")
    
    # Initialize
    if 'db' not in st.session_state:
        st.session_state.db = RingDatabase()
        st.session_state.db_loaded = False
    
    # Sidebar
    with st.sidebar:
        st.header("Database")
        
        if st.button("📂 Load Database", type="primary"):
            with st.spinner("Loading..."):
                if st.session_state.db.load_database():
                    st.session_state.db_loaded = True
                    st.success(f"✅ Loaded: {len(st.session_state.db.image_paths)} images")
                    st.rerun()
                else:
                    st.error("❌ Database not found. Run build_database.py first")
        
        if st.session_state.db_loaded:
            st.info(f"📊 **{len(st.session_state.db.image_paths)}** ring images ready")
        
        st.divider()
        st.header("Search Settings")
        top_k = st.slider("Results to show", 3, 12, 9)
    
    # Main content
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("1. Upload Ring")
        
        uploaded_file = st.file_uploader(
            "Choose a ring image",
            type=['jpg', 'jpeg', 'png'],
            key="uploader"
        )
        
        if uploaded_file is not None:
            # Save temp file
            temp_path = "temp_query.jpg"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, width=300)
            
            if st.session_state.db_loaded:
                if st.button("🔍 Search Similar", type="primary"):
                    with st.spinner("Searching through database..."):
                        results = st.session_state.db.search_similar(temp_path, top_k=top_k)
                        
                        if results:
                            st.session_state.results = results
                            st.success(f"✅ Found {len(results)} similar rings!")
                        else:
                            st.warning("No similar rings found")
            else:
                st.warning("Please load database first")
    
    with col2:
        if 'results' in st.session_state and st.session_state.results:
            st.subheader("2. Search Results")
            
            # Display grid
            cols = st.columns(3)
            for i, result in enumerate(st.session_state.results):
                with cols[i % 3]:
                    try:
                        # Load and display result image
                        img = Image.open(result['path'])
                        img.thumbnail((200, 200))
                        st.image(img, width=180)
                        
                        # Display similarity with color
                        sim = result['similarity']
                        if sim > 0.7:
                            color = "green"
                            emoji = "🎯"
                        elif sim > 0.5:
                            color = "orange"
                            emoji = "👍"
                        else:
                            color = "red"
                            emoji = "👀"
                        
                        st.markdown(
                            f'<div style="background:{color};color:white;padding:8px;'
                            f'border-radius:5px;text-align:center;margin:5px 0;">'
                            f'{emoji} <b>{sim:.1%} similar</b></div>',
                            unsafe_allow_html=True
                        )
                        
                        # File name
                        st.caption(result['filename'][:25])
                        
                    except Exception as e:
                        st.write(f"Result {i+1}: {result['similarity']:.1%}")
    
    # Footer
    st.sidebar.divider()
    st.sidebar.info("**System Status:**")
    if st.session_state.db_loaded:
        st.sidebar.success("✅ Ready for search")
    else:
        st.sidebar.warning("⚠️ Database not loaded")

if __name__ == "__main__":
    # Clean temp files
    if os.path.exists("temp_query.jpg"):
        os.remove("temp_query.jpg")
    main()



