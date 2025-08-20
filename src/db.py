import asyncio
import asyncpg
import psycopg2
from psycopg2.extras import RealDictCursor
import numpy as np
from typing import List, Dict, Optional, Tuple
from pgvector.psycopg2 import register_vector
from src.config import DATABASE_URL, MODEL_DIMENSIONS

class Database:
    def __init__(self):
        self.conn = None
        self.async_pool = None
        
    def connect(self):
        """Establish synchronous database connection"""
        if not self.conn:
            self.conn = psycopg2.connect(DATABASE_URL)
            register_vector(self.conn)
        return self.conn
    
    async def connect_async(self):
        """Establish async connection pool"""
        if not self.async_pool:
            self.async_pool = await asyncpg.create_pool(DATABASE_URL)
        return self.async_pool
    
    def close(self):
        """Close database connections"""
        if self.conn:
            self.conn.close()
            self.conn = None
        if self.async_pool:
            asyncio.create_task(self.async_pool.close())
            self.async_pool = None
    
    def init_db(self):
        """Initialize database with required tables and extensions"""
        conn = self.connect()
        cur = conn.cursor()
        
        try:
            # Create pgvector extension
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            
            # Create documents table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id SERIAL PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    language VARCHAR(10),
                    created_at TIMESTAMP DEFAULT NOW()
                )
            """)
            
            # Create embeddings table with dynamic vector size
            cur.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    id SERIAL PRIMARY KEY,
                    doc_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
                    model VARCHAR(50) NOT NULL,
                    embedding vector,
                    created_at TIMESTAMP DEFAULT NOW(),
                    UNIQUE(doc_id, model)
                )
            """)
            
            # Create indexes for faster search
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_embeddings_doc_id 
                ON embeddings(doc_id)
            """)
            
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_embeddings_model 
                ON embeddings(model)
            """)
            
            conn.commit()
            print("Database initialized successfully")
            
        except Exception as e:
            conn.rollback()
            print(f"Error initializing database: {e}")
            raise
        finally:
            cur.close()
    
    def add_document(self, title: str, content: str, language: Optional[str] = None) -> int:
        """Add a document to the database"""
        conn = self.connect()
        cur = conn.cursor()
        
        try:
            cur.execute("""
                INSERT INTO documents (title, content, language)
                VALUES (%s, %s, %s)
                RETURNING id
            """, (title, content, language))
            
            doc_id = cur.fetchone()[0]
            conn.commit()
            return doc_id
            
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            cur.close()
    
    def add_documents_batch(self, documents: List[Dict]) -> List[int]:
        """Add multiple documents in batch"""
        conn = self.connect()
        cur = conn.cursor()
        
        try:
            doc_ids = []
            for doc in documents:
                cur.execute("""
                    INSERT INTO documents (title, content, language)
                    VALUES (%s, %s, %s)
                    RETURNING id
                """, (doc['title'], doc['content'], doc.get('language')))
                doc_ids.append(cur.fetchone()[0])
            
            conn.commit()
            return doc_ids
            
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            cur.close()
    
    def get_document(self, doc_id: int) -> Optional[Dict]:
        """Get a document by ID"""
        conn = self.connect()
        cur = conn.cursor(cursor_factory=RealDictCursor)
        
        try:
            cur.execute("SELECT * FROM documents WHERE id = %s", (doc_id,))
            return cur.fetchone()
        finally:
            cur.close()
    
    def get_all_documents(self) -> List[Dict]:
        """Get all documents"""
        conn = self.connect()
        cur = conn.cursor(cursor_factory=RealDictCursor)
        
        try:
            cur.execute("SELECT * FROM documents ORDER BY id")
            return cur.fetchall()
        finally:
            cur.close()
    
    def delete_document(self, doc_id: int) -> bool:
        """Delete a document and its embeddings"""
        conn = self.connect()
        cur = conn.cursor()
        
        try:
            cur.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
            deleted = cur.rowcount > 0
            conn.commit()
            return deleted
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            cur.close()
    
    def delete_all_documents(self) -> int:
        """Delete all documents and their embeddings"""
        conn = self.connect()
        cur = conn.cursor()
        
        try:
            cur.execute("DELETE FROM documents")
            deleted_count = cur.rowcount
            conn.commit()
            return deleted_count
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            cur.close()
    
    def add_embedding(self, doc_id: int, model: str, embedding: np.ndarray):
        """Add or update embedding for a document"""
        conn = self.connect()
        cur = conn.cursor()
        
        try:
            cur.execute("""
                INSERT INTO embeddings (doc_id, model, embedding)
                VALUES (%s, %s, %s)
                ON CONFLICT (doc_id, model)
                DO UPDATE SET embedding = EXCLUDED.embedding, created_at = NOW()
            """, (doc_id, model, embedding.tolist()))
            
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            cur.close()
    
    def add_embeddings_batch(self, embeddings: List[Tuple[int, str, np.ndarray]]):
        """Add multiple embeddings in batch"""
        conn = self.connect()
        cur = conn.cursor()
        
        try:
            for doc_id, model, embedding in embeddings:
                cur.execute("""
                    INSERT INTO embeddings (doc_id, model, embedding)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (doc_id, model)
                    DO UPDATE SET embedding = EXCLUDED.embedding, created_at = NOW()
                """, (doc_id, model, embedding.tolist()))
            
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            cur.close()
    
    def search_similar(self, query_embedding: np.ndarray, model: str, 
                      top_k: int = 10, language: Optional[str] = None) -> List[Dict]:
        """Search for similar documents using cosine similarity"""
        conn = self.connect()
        cur = conn.cursor(cursor_factory=RealDictCursor)
        
        try:
            if language:
                query = """
                    SELECT d.*, 
                           1 - (e.embedding <=> %s::vector) as similarity
                    FROM documents d
                    JOIN embeddings e ON d.id = e.doc_id
                    WHERE e.model = %s AND d.language = %s
                    ORDER BY e.embedding <=> %s::vector
                    LIMIT %s
                """
                cur.execute(query, (query_embedding.tolist(), model, language, 
                                   query_embedding.tolist(), top_k))
            else:
                query = """
                    SELECT d.*, 
                           1 - (e.embedding <=> %s::vector) as similarity
                    FROM documents d
                    JOIN embeddings e ON d.id = e.doc_id
                    WHERE e.model = %s
                    ORDER BY e.embedding <=> %s::vector
                    LIMIT %s
                """
                cur.execute(query, (query_embedding.tolist(), model, 
                                   query_embedding.tolist(), top_k))
            
            return cur.fetchall()
        finally:
            cur.close()
    
    def get_stats(self) -> Dict:
        """Get database statistics"""
        conn = self.connect()
        cur = conn.cursor()
        
        try:
            stats = {}
            
            # Count documents
            cur.execute("SELECT COUNT(*) FROM documents")
            stats['total_documents'] = cur.fetchone()[0]
            
            # Count by language
            cur.execute("""
                SELECT language, COUNT(*) 
                FROM documents 
                GROUP BY language
            """)
            stats['documents_by_language'] = dict(cur.fetchall())
            
            # Count embeddings by model
            cur.execute("""
                SELECT model, COUNT(*) 
                FROM embeddings 
                GROUP BY model
            """)
            stats['embeddings_by_model'] = dict(cur.fetchall())
            
            return stats
        finally:
            cur.close()
    
    def clear_embeddings(self, model: Optional[str] = None):
        """Clear embeddings for a specific model or all"""
        conn = self.connect()
        cur = conn.cursor()
        
        try:
            if model:
                cur.execute("DELETE FROM embeddings WHERE model = %s", (model,))
            else:
                cur.execute("DELETE FROM embeddings")
            
            deleted = cur.rowcount
            conn.commit()
            return deleted
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            cur.close()
    
    def get_documents_without_embeddings(self, model: str) -> List[Dict]:
        """Get documents that don't have embeddings for a specific model"""
        conn = self.connect()
        cur = conn.cursor(cursor_factory=RealDictCursor)
        
        try:
            cur.execute("""
                SELECT d.* FROM documents d
                LEFT JOIN embeddings e ON d.id = e.doc_id AND e.model = %s
                WHERE e.id IS NULL
                ORDER BY d.id
            """, (model,))
            return cur.fetchall()
        finally:
            cur.close()

# Global database instance
db = Database()