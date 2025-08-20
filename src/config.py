import os
from dotenv import load_dotenv

load_dotenv()

# Database
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://localhost/semantic_search")

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
COHERE_API_KEY = os.getenv("COHERE_API_KEY")
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY")

# Model Settings
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "openai")
EMBEDDING_CACHE_TTL = int(os.getenv("EMBEDDING_CACHE_TTL", "3600"))
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "100"))

# Model Names
OPENAI_MODEL_NAME = os.getenv("OPENAI_MODEL_NAME", "text-embedding-3-small")
GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "models/text-embedding-004")
LOCAL_MODEL_NAME = os.getenv("LOCAL_MODEL_NAME", "sentence-transformers/paraphrase-multilingual-mpnet-base-v2")

# Model Dimensions
MODEL_DIMENSIONS = {
    "openai": 1536,
    "openai-large": 3072,
    "gemini": 768,
    "cohere": 1024,
    "voyage": 1024,
    "local": 768,
}

# Available Models
AVAILABLE_MODELS = ["openai", "gemini", "cohere", "voyage", "local"]