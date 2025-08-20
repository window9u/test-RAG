import os
import numpy as np
from typing import List, Optional
from abc import ABC, abstractmethod
import asyncio
from concurrent.futures import ThreadPoolExecutor

# Import configurations
from src.config import (
    OPENAI_API_KEY, GEMINI_API_KEY, COHERE_API_KEY, VOYAGE_API_KEY,
    OPENAI_MODEL_NAME, GEMINI_MODEL_NAME, LOCAL_MODEL_NAME,
    MODEL_DIMENSIONS, MAX_BATCH_SIZE
)

class EmbedderBase(ABC):
    """Abstract base class for all embedding models"""
    
    @abstractmethod
    def embed_text(self, text: str) -> np.ndarray:
        """Embed a single text (for documents)"""
        pass
    
    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Embed multiple texts (for documents)"""
        pass
    
    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a search query"""
        pass
    
    @abstractmethod
    def embed_query_batch(self, queries: List[str]) -> List[np.ndarray]:
        """Embed multiple search queries"""
        pass
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the dimension of embeddings"""
        pass
    
    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the model name"""
        pass
    
    @property
    @abstractmethod
    def cost_per_1k_tokens(self) -> float:
        """Return the cost per 1000 tokens"""
        pass

class OpenAIEmbedder(EmbedderBase):
    """OpenAI embedding model"""
    
    def __init__(self, model_name: Optional[str] = None):
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY not found in environment")
        
        import openai
        self.client = openai.OpenAI(api_key=OPENAI_API_KEY)
        self._model_name = model_name or OPENAI_MODEL_NAME
        self._dimension = 1536 if "small" in self._model_name else 3072
    
    def embed_text(self, text: str) -> np.ndarray:
        response = self.client.embeddings.create(
            model=self._model_name,
            input=text
        )
        return np.array(response.data[0].embedding)
    
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        embeddings = []
        for i in range(0, len(texts), MAX_BATCH_SIZE):
            batch = texts[i:i + MAX_BATCH_SIZE]
            response = self.client.embeddings.create(
                model=self._model_name,
                input=batch
            )
            embeddings.extend([np.array(e.embedding) for e in response.data])
        return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        """OpenAI uses same embedding for queries and documents"""
        return self.embed_text(query)
    
    def embed_query_batch(self, queries: List[str]) -> List[np.ndarray]:
        """OpenAI uses same embedding for queries and documents"""
        return self.embed_batch(queries)
    
    @property
    def dimension(self) -> int:
        return self._dimension
    
    @property
    def model_name(self) -> str:
        return self._model_name
    
    @property
    def cost_per_1k_tokens(self) -> float:
        return 0.00002 if "small" in self._model_name else 0.00013

class GeminiEmbedder(EmbedderBase):
    """Google Gemini embedding model"""
    
    def __init__(self, model_name: Optional[str] = None):
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY not found in environment")
        
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        self._model_name = model_name or GEMINI_MODEL_NAME
        self.model = genai.GenerativeModel(self._model_name)
    
    def embed_text(self, text: str) -> np.ndarray:
        import google.generativeai as genai
        result = genai.embed_content(
            model=self._model_name,
            content=text,
            task_type="retrieval_document"
        )
        return np.array(result['embedding'])
    
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        import google.generativeai as genai
        embeddings = []
        for i in range(0, len(texts), MAX_BATCH_SIZE):
            batch = texts[i:i + MAX_BATCH_SIZE]
            for text in batch:
                result = genai.embed_content(
                    model=self._model_name,
                    content=text,
                    task_type="retrieval_document"
                )
                embeddings.append(np.array(result['embedding']))
        return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a query using retrieval_query task type"""
        import google.generativeai as genai
        result = genai.embed_content(
            model=self._model_name,
            content=query,
            task_type="retrieval_query"  # Different from documents!
        )
        return np.array(result['embedding'])
    
    def embed_query_batch(self, queries: List[str]) -> List[np.ndarray]:
        """Embed multiple queries using retrieval_query task type"""
        import google.generativeai as genai
        embeddings = []
        for i in range(0, len(queries), MAX_BATCH_SIZE):
            batch = queries[i:i + MAX_BATCH_SIZE]
            for query in batch:
                result = genai.embed_content(
                    model=self._model_name,
                    content=query,
                    task_type="retrieval_query"  # Different from documents!
                )
                embeddings.append(np.array(result['embedding']))
        return embeddings
    
    @property
    def dimension(self) -> int:
        return 768
    
    @property
    def model_name(self) -> str:
        return self._model_name
    
    @property
    def cost_per_1k_tokens(self) -> float:
        return 0.0  # Free tier available

class CohereEmbedder(EmbedderBase):
    """Cohere embedding model"""
    
    def __init__(self, model_name: str = "embed-multilingual-v3.0"):
        if not COHERE_API_KEY:
            raise ValueError("COHERE_API_KEY not found in environment")
        
        import cohere
        self.client = cohere.Client(COHERE_API_KEY)
        self._model_name = model_name
    
    def embed_text(self, text: str) -> np.ndarray:
        response = self.client.embed(
            texts=[text],
            model=self._model_name,
            input_type="search_document"
        )
        return np.array(response.embeddings[0])
    
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        embeddings = []
        for i in range(0, len(texts), 96):  # Cohere batch limit
            batch = texts[i:i + 96]
            response = self.client.embed(
                texts=batch,
                model=self._model_name,
                input_type="search_document"
            )
            embeddings.extend([np.array(e) for e in response.embeddings])
        return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a query using search_query input type"""
        response = self.client.embed(
            texts=[query],
            model=self._model_name,
            input_type="search_query"  # Different from documents!
        )
        return np.array(response.embeddings[0])
    
    def embed_query_batch(self, queries: List[str]) -> List[np.ndarray]:
        """Embed multiple queries using search_query input type"""
        embeddings = []
        for i in range(0, len(queries), 96):  # Cohere batch limit
            batch = queries[i:i + 96]
            response = self.client.embed(
                texts=batch,
                model=self._model_name,
                input_type="search_query"  # Different from documents!
            )
            embeddings.extend([np.array(e) for e in response.embeddings])
        return embeddings
    
    @property
    def dimension(self) -> int:
        return 1024
    
    @property
    def model_name(self) -> str:
        return self._model_name
    
    @property
    def cost_per_1k_tokens(self) -> float:
        return 0.0001

class VoyageEmbedder(EmbedderBase):
    """Voyage AI embedding model"""
    
    def __init__(self, model_name: str = "voyage-multilingual-2"):
        if not VOYAGE_API_KEY:
            raise ValueError("VOYAGE_API_KEY not found in environment")
        
        import voyageai
        self.client = voyageai.Client(api_key=VOYAGE_API_KEY)
        self._model_name = model_name
    
    def embed_text(self, text: str) -> np.ndarray:
        result = self.client.embed(
            [text],
            model=self._model_name,
            input_type="document"
        )
        return np.array(result.embeddings[0])
    
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        embeddings = []
        for i in range(0, len(texts), 128):  # Voyage batch limit
            batch = texts[i:i + 128]
            result = self.client.embed(
                batch,
                model=self._model_name,
                input_type="document"
            )
            embeddings.extend([np.array(e) for e in result.embeddings])
        return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a query using query input type"""
        result = self.client.embed(
            [query],
            model=self._model_name,
            input_type="query"  # Different from documents!
        )
        return np.array(result.embeddings[0])
    
    def embed_query_batch(self, queries: List[str]) -> List[np.ndarray]:
        """Embed multiple queries using query input type"""
        embeddings = []
        for i in range(0, len(queries), 128):  # Voyage batch limit
            batch = queries[i:i + 128]
            result = self.client.embed(
                batch,
                model=self._model_name,
                input_type="query"  # Different from documents!
            )
            embeddings.extend([np.array(e) for e in result.embeddings])
        return embeddings
    
    @property
    def dimension(self) -> int:
        return 1024
    
    @property
    def model_name(self) -> str:
        return self._model_name
    
    @property
    def cost_per_1k_tokens(self) -> float:
        return 0.00012

class LocalEmbedder(EmbedderBase):
    """Local Sentence Transformers embedding model"""
    
    def __init__(self, model_name: Optional[str] = None):
        from sentence_transformers import SentenceTransformer
        self._model_name = model_name or LOCAL_MODEL_NAME
        self.model = SentenceTransformer(self._model_name)
        self._dimension = self.model.get_sentence_embedding_dimension()
    
    def embed_text(self, text: str) -> np.ndarray:
        return self.model.encode(text, convert_to_numpy=True)
    
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        return [self.model.encode(text, convert_to_numpy=True) for text in texts]
    
    def embed_query(self, query: str) -> np.ndarray:
        """Local models typically use same embedding for queries and documents"""
        return self.embed_text(query)
    
    def embed_query_batch(self, queries: List[str]) -> List[np.ndarray]:
        """Local models typically use same embedding for queries and documents"""
        return self.embed_batch(queries)
    
    @property
    def dimension(self) -> int:
        return self._dimension
    
    @property
    def model_name(self) -> str:
        return self._model_name
    
    @property
    def cost_per_1k_tokens(self) -> float:
        return 0.0  # Free, runs locally

class EmbedderFactory:
    """Factory class to create embedder instances"""
    
    _instances = {}
    
    @classmethod
    def get_embedder(cls, model_name: str) -> EmbedderBase:
        """Get or create an embedder instance"""
        if model_name not in cls._instances:
            if model_name == "openai" or model_name.startswith("openai"):
                cls._instances[model_name] = OpenAIEmbedder()
            elif model_name == "gemini":
                cls._instances[model_name] = GeminiEmbedder()
            elif model_name == "cohere":
                cls._instances[model_name] = CohereEmbedder()
            elif model_name == "voyage":
                cls._instances[model_name] = VoyageEmbedder()
            elif model_name == "local":
                cls._instances[model_name] = LocalEmbedder()
            else:
                raise ValueError(f"Unknown model: {model_name}")
        
        return cls._instances[model_name]
    
    @classmethod
    def list_models(cls) -> List[str]:
        """List available models"""
        models = ["openai", "gemini", "cohere", "voyage", "local"]
        available = []
        
        for model in models:
            try:
                # Check if API key exists for cloud models
                if model == "openai" and OPENAI_API_KEY:
                    available.append(model)
                elif model == "gemini" and GEMINI_API_KEY:
                    available.append(model)
                elif model == "cohere" and COHERE_API_KEY:
                    available.append(model)
                elif model == "voyage" and VOYAGE_API_KEY:
                    available.append(model)
                elif model == "local":
                    available.append(model)
            except:
                pass
        
        return available
    
    @classmethod
    def clear_cache(cls):
        """Clear all cached embedder instances"""
        cls._instances.clear()