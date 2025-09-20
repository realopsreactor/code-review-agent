"""
Code Embedding Module for Semantic Similarity Analysis
Uses transformer models to create code embeddings
"""

import os
import pickle
from typing import List, Optional, Dict, Any
import numpy as np
from pathlib import Path
import logging

try:
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer, AutoModel
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

logger = logging.getLogger(__name__)


class CodeEmbedder:
    """Creates semantic embeddings for code snippets"""
    
    def __init__(self, model_path: str = "models/embeddings", model_name: str = "microsoft/codebert-base"):
        self.model_path = Path(model_path)
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.cache = {}
        self.cache_file = self.model_path / "embedding_cache.pkl"
        
        # Create model directory if it doesn't exist
        self.model_path.mkdir(parents=True, exist_ok=True)
        
        # Load cache if it exists
        self._load_cache()
        
        # Initialize model
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the embedding model"""
        if not TRANSFORMERS_AVAILABLE:
            logger.warning("Transformers not available. Using fallback embedding.")
            return
        
        try:
            # Try to use sentence-transformers first (easier API)
            if "sentence-transformers" in self.model_name or "all-" in self.model_name:
                self.model = SentenceTransformer(self.model_name)
                logger.info(f"Loaded SentenceTransformer model: {self.model_name}")
            else:
                # Use transformers directly for code-specific models
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.model = AutoModel.from_pretrained(self.model_name)
                logger.info(f"Loaded transformer model: {self.model_name}")
                
        except Exception as e:
            logger.error(f"Failed to load model {self.model_name}: {e}")
            # Fallback to a basic model
            try:
                self.model = SentenceTransformer('all-MiniLM-L6-v2')
                self.model_name = 'all-MiniLM-L6-v2'
                logger.info("Loaded fallback model: all-MiniLM-L6-v2")
            except Exception as fallback_error:
                logger.error(f"Failed to load fallback model: {fallback_error}")
                self.model = None
    
    def encode(self, code: str, use_cache: bool = True) -> np.ndarray:
        """Create embedding for code snippet"""
        
        if not code or not code.strip():
            return np.zeros(384)  # Default embedding size
        
        # Check cache first
        if use_cache and code in self.cache:
            return self.cache[code]
        
        # Clean and preprocess code
        processed_code = self._preprocess_code(code)
        
        try:
            if self.model is None:
                # Fallback: simple hash-based embedding
                embedding = self._fallback_embedding(processed_code)
            elif hasattr(self.model, 'encode'):
                # SentenceTransformer
                embedding = self.model.encode(processed_code)
            else:
                # Manual transformer encoding
                embedding = self._manual_encode(processed_code)
            
            # Cache the result
            if use_cache:
                self.cache[code] = embedding
                self._save_cache()
            
            return embedding
            
        except Exception as e:
            logger.error(f"Encoding error: {e}")
            return self._fallback_embedding(processed_code)
    
    def _preprocess_code(self, code: str) -> str:
        """Clean and preprocess code for better embeddings"""
        
        # Remove excessive whitespace
        lines = [line.rstrip() for line in code.split('\n')]
        cleaned_lines = []
        
        for line in lines:
            # Skip empty lines and simple comments
            if line.strip() and not line.strip().startswith('#'):
                cleaned_lines.append(line)
        
        # Limit length to avoid token limits
        processed = '\n'.join(cleaned_lines)
        if len(processed) > 2000:  # Rough character limit
            processed = processed[:2000] + "..."
        
        return processed
    
    def _manual_encode(self, text: str) -> np.ndarray:
        """Manual encoding using transformer model"""
        
        if self.tokenizer is None or self.model is None:
            return self._fallback_embedding(text)
        
        try:
            # Tokenize
            inputs = self.tokenizer(
                text, 
                padding=True, 
                truncation=True, 
                max_length=512,
                return_tensors='pt'
            )
            
            # Get embeddings
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Use mean pooling of last hidden state
                embeddings = outputs.last_hidden_state.mean(dim=1)
                
            return embeddings.numpy().flatten()
            
        except Exception as e:
            logger.error(f"Manual encoding error: {e}")
            return self._fallback_embedding(text)
    
    def _fallback_embedding(self, text: str) -> np.ndarray:
        """Create a simple hash-based embedding as fallback"""
        
        # Simple hash-based embedding
        import hashlib
        
        # Create multiple hash features
        features = []
        
        # Character-level features
        char_counts = np.zeros(256)
        for char in text:
            char_counts[ord(char) % 256] += 1
        features.extend(char_counts[:50])  # First 50 character features
        
        # Word-level features
        words = text.split()
        word_hashes = [hash(word) % 1000 for word in words[:20]]  # First 20 words
        while len(word_hashes) < 20:
            word_hashes.append(0)
        features.extend(word_hashes)
        
        # Text statistics
        features.extend([
            len(text),
            len(words),
            len(text.split('\n')),
            text.count('{'),
            text.count('('),
            text.count('def '),
            text.count('class '),
            text.count('import '),
            text.count('return '),
            text.count('if ')
        ])
        
        # Ensure consistent size
        while len(features) < 384:
            features.append(0.0)
        
        # Normalize
        features = np.array(features[:384], dtype=np.float32)
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
            
        return features
    
    def compute_similarity(self, code1: str, code2: str) -> float:
        """Compute cosine similarity between two code snippets"""
        
        embedding1 = self.encode(code1)
        embedding2 = self.encode(code2)
        
        # Compute cosine similarity
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = dot_product / (norm1 * norm2)
        return float(similarity)
    
    def find_similar_code(self, target_code: str, code_database: List[str], top_k: int = 5) -> List[Dict[str, Any]]:
        """Find similar code snippets from a database"""
        
        target_embedding = self.encode(target_code)
        similarities = []
        
        for i, code in enumerate(code_database):
            similarity = self.compute_similarity(target_code, code)
            similarities.append({
                'index': i,
                'code': code,
                'similarity': similarity
            })
        
        # Sort by similarity and return top k
        similarities.sort(key=lambda x: x['similarity'], reverse=True)
        return similarities[:top_k]
    
    def _load_cache(self):
        """Load embedding cache from disk"""
        try:
            if self.cache_file.exists():
                with open(self.cache_file, 'rb') as f:
                    self.cache = pickle.load(f)
                logger.info(f"Loaded {len(self.cache)} cached embeddings")
        except Exception as e:
            logger.warning(f"Failed to load cache: {e}")
            self.cache = {}
    
    def _save_cache(self):
        """Save embedding cache to disk"""
        try:
            with open(self.cache_file, 'wb') as f:
                pickle.dump(self.cache, f)
        except Exception as e:
            logger.warning(f"Failed to save cache: {e}")
    
    def clear_cache(self):
        """Clear the embedding cache"""
        self.cache = {}
        if self.cache_file.exists():
            self.cache_file.unlink()
        logger.info("Embedding cache cleared")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        return {
            'model_name': self.model_name,
            'model_loaded': self.model is not None,
            'cache_size': len(self.cache),
            'transformers_available': TRANSFORMERS_AVAILABLE
        }
