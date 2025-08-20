import time
import json
from typing import List, Dict, Optional, Tuple
from src.db import db
from src.embedders import EmbedderFactory
import numpy as np

class SearchEngine:
    """Main search engine for semantic search operations"""
    
    def __init__(self, model_name: str = "openai"):
        self.current_model = model_name
        self.embedder = EmbedderFactory.get_embedder(model_name)
        self.cache = {}  # Simple in-memory cache
    
    def switch_model(self, model_name: str):
        """Switch to a different embedding model"""
        self.current_model = model_name
        self.embedder = EmbedderFactory.get_embedder(model_name)
        self.cache.clear()  # Clear cache when switching models
    
    def add_document(self, title: str, content: str, language: Optional[str] = None) -> int:
        """Add a document and generate its embedding"""
        # Add document to database
        doc_id = db.add_document(title, content, language)
        
        # Generate embedding
        full_text = f"{title}\n{content}"
        embedding = self.embedder.embed_text(full_text)
        
        # Store embedding
        db.add_embedding(doc_id, self.current_model, embedding)
        
        return doc_id
    
    def add_documents_batch(self, documents: List[Dict]) -> Tuple[List[int], float]:
        """Add multiple documents in batch"""
        start_time = time.time()
        
        # Add documents to database
        doc_ids = db.add_documents_batch(documents)
        
        # Prepare texts for embedding
        texts = [f"{doc['title']}\n{doc['content']}" for doc in documents]
        
        # Generate embeddings in batch
        embeddings = self.embedder.embed_batch(texts)
        
        # Store embeddings
        embedding_data = [(doc_id, self.current_model, emb) 
                         for doc_id, emb in zip(doc_ids, embeddings)]
        db.add_embeddings_batch(embedding_data)
        
        elapsed = time.time() - start_time
        return doc_ids, elapsed
    
    def add_from_file(self, filepath: str) -> Tuple[int, float]:
        """Load documents from JSON file and add them"""
        with open(filepath, 'r', encoding='utf-8') as f:
            documents = json.load(f)
        
        if not isinstance(documents, list):
            documents = [documents]
        
        doc_ids, elapsed = self.add_documents_batch(documents)
        return len(doc_ids), elapsed
    
    def search(self, query: str, top_k: int = 10, 
              language: Optional[str] = None) -> List[Dict]:
        """Search for similar documents"""
        # Generate query embedding (using embed_query for proper task type)
        cache_key = f"{self.current_model}:query:{query}"  # Added 'query' prefix for cache clarity
        if cache_key in self.cache:
            query_embedding = self.cache[cache_key]
        else:
            query_embedding = self.embedder.embed_query(query)  # Use embed_query instead of embed_text!
            self.cache[cache_key] = query_embedding
        
        # Search in database
        results = db.search_similar(query_embedding, self.current_model, 
                                   top_k, language)
        
        return results
    
    def delete_document(self, doc_id: int) -> bool:
        """Delete a document and its embeddings"""
        return db.delete_document(doc_id)
    
    def generate_missing_embeddings(self) -> int:
        """Generate embeddings for documents that don't have them for current model"""
        documents = db.get_documents_without_embeddings(self.current_model)
        
        if not documents:
            return 0
        
        texts = [f"{doc['title']}\n{doc['content']}" for doc in documents]
        embeddings = self.embedder.embed_batch(texts)
        
        embedding_data = [(doc['id'], self.current_model, emb) 
                         for doc, emb in zip(documents, embeddings)]
        db.add_embeddings_batch(embedding_data)
        
        return len(documents)
    
    def benchmark(self, test_queries: Optional[List[str]] = None) -> Dict:
        """Benchmark current model performance"""
        stats = {}
        
        # Test embedding speed
        test_text = "This is a test text for benchmarking embedding speed."
        start = time.time()
        for _ in range(10):
            self.embedder.embed_text(test_text)
        embed_time = (time.time() - start) / 10
        stats['embed_time_ms'] = embed_time * 1000
        
        # Test search speed
        if test_queries:
            search_times = []
            for query in test_queries[:5]:
                start = time.time()
                self.search(query, top_k=10)
                search_times.append(time.time() - start)
            stats['avg_search_time_ms'] = np.mean(search_times) * 1000
        
        # Model info
        stats['model'] = self.current_model
        stats['dimension'] = self.embedder.dimension
        stats['cost_per_1k'] = self.embedder.cost_per_1k_tokens
        
        # Database stats
        db_stats = db.get_stats()
        stats.update(db_stats)
        
        return stats
    
    def compare_models(self, models: List[str], test_queries: List[str]) -> Dict:
        """Compare performance of different models"""
        results = {}
        original_model = self.current_model
        
        for model in models:
            try:
                self.switch_model(model)
                
                # Generate missing embeddings
                generated = self.generate_missing_embeddings()
                
                # Benchmark
                bench = self.benchmark(test_queries)
                
                # Test cross-lingual search
                if test_queries:
                    # Assuming first query is Korean, second is English
                    ko_results = self.search(test_queries[0], top_k=5)
                    en_results = self.search(test_queries[1] if len(test_queries) > 1 
                                           else test_queries[0], top_k=5)
                    
                    bench['sample_ko_results'] = len(ko_results)
                    bench['sample_en_results'] = len(en_results)
                
                results[model] = bench
                
            except Exception as e:
                results[model] = {'error': str(e)}
        
        # Restore original model
        self.switch_model(original_model)
        
        return results
    
    def clear_cache(self):
        """Clear the embedding cache"""
        self.cache.clear()
        EmbedderFactory.clear_cache()
    
    def get_stats(self) -> Dict:
        """Get current statistics"""
        stats = db.get_stats()
        stats['current_model'] = self.current_model
        stats['cache_size'] = len(self.cache)
        stats['available_models'] = EmbedderFactory.list_models()
        return stats