-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create documents table
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    language VARCHAR(10),
    created_at TIMESTAMP DEFAULT NOW()
);

-- Create embeddings table with dynamic vector size
CREATE TABLE IF NOT EXISTS embeddings (
    id SERIAL PRIMARY KEY,
    doc_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    model VARCHAR(50) NOT NULL,
    embedding vector,
    created_at TIMESTAMP DEFAULT NOW(),
    UNIQUE(doc_id, model)
);

-- Create indexes for faster operations
CREATE INDEX IF NOT EXISTS idx_embeddings_doc_id ON embeddings(doc_id);
CREATE INDEX IF NOT EXISTS idx_embeddings_model ON embeddings(model);

-- Create index for vector similarity search (will be created per model when needed)
-- Example: CREATE INDEX ON embeddings USING ivfflat (embedding vector_cosine_ops) WHERE model = 'openai';

-- Grant permissions
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO semantic_user;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO semantic_user;