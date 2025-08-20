#!/usr/bin/env python3
import sys
import json
import time
from typing import Optional
from src.db import db
from src.search import SearchEngine
from src.embedders import EmbedderFactory
from src.config import DEFAULT_MODEL

class InteractiveTerminal:
    """Interactive terminal for semantic search"""
    
    def __init__(self):
        self.engine = None
        self.current_model = DEFAULT_MODEL
        self.init_database()
        self.init_engine()
    
    def init_database(self):
        """Initialize database if needed"""
        try:
            db.init_db()
        except Exception as e:
            print(f"Database initialization error: {e}")
            sys.exit(1)
    
    def init_engine(self):
        """Initialize search engine"""
        try:
            self.engine = SearchEngine(self.current_model)
            print(f"Initialized with model: {self.current_model}")
        except Exception as e:
            print(f"Error initializing model {self.current_model}: {e}")
            print("Trying local model...")
            self.current_model = "local"
            try:
                self.engine = SearchEngine("local")
            except:
                print("Failed to initialize any model. Check your configuration.")
                sys.exit(1)
    
    def print_help(self):
        """Print help message"""
        print("""
Commands:
  add "title" "content" [lang]  - Add document
  add_file <path>               - Add documents from JSON file
  s <query>                     - Search documents
  s/<lang> <query>              - Search with language filter
  s/<n> <query>                 - Search top N results
  del <id>                      - Delete document by ID
  model <name>                  - Switch embedding model
  models                        - List available models
  bench                         - Benchmark current model
  compare <model1> <model2>... - Compare models
  stats                         - Show database statistics
  clear                         - Clear embeddings cache
  clear_emb [model]            - Clear embeddings for model
  clear_all/delete_all         - Delete ALL documents (with confirmation)
  list                         - List all documents
  init_emb                     - Generate missing embeddings
  help                         - Show this help
  q/quit/exit                  - Exit
        """)
    
    def parse_command(self, cmd: str):
        """Parse and execute command"""
        if not cmd.strip():
            return
        
        parts = cmd.strip().split(maxsplit=1)
        action = parts[0].lower()
        args = parts[1] if len(parts) > 1 else ""
        
        # Exit commands
        if action in ['q', 'quit', 'exit']:
            print("Goodbye!")
            sys.exit(0)
        
        # Help
        elif action == 'help':
            self.print_help()
        
        # Add document
        elif action == 'add':
            self.add_document(args)
        
        # Add from file
        elif action == 'add_file':
            self.add_from_file(args.strip())
        
        # Search
        elif action == 's' or action.startswith('s/'):
            self.search(action, args)
        
        # Delete
        elif action in ['del', 'delete', 'd']:
            self.delete_document(args)
        
        # Model management
        elif action == 'model':
            self.switch_model(args.strip())
        
        elif action == 'models':
            self.list_models()
        
        # Benchmarking
        elif action in ['bench', 'benchmark', 'b']:
            self.benchmark()
        
        elif action in ['compare', 'comp', 'c']:
            self.compare_models(args)
        
        # Statistics
        elif action == 'stats':
            self.show_stats()
        
        # Clear operations
        elif action == 'clear':
            self.clear_cache()
        
        elif action == 'clear_emb':
            self.clear_embeddings(args.strip() if args else None)
        
        # Clear all documents
        elif action in ['clear_all', 'delete_all', 'remove_all']:
            self.clear_all_documents()
        
        # List documents
        elif action in ['list', 'ls', 'l']:
            self.list_documents()
        
        # Initialize embeddings
        elif action == 'init_emb':
            self.init_embeddings()
        
        else:
            print(f"Unknown command: {action}. Type 'help' for commands.")
    
    def add_document(self, args: str):
        """Add a document"""
        try:
            # Parse arguments - expecting "title" "content" [language]
            import shlex
            parts = shlex.split(args)
            
            if len(parts) < 2:
                print("Usage: add \"title\" \"content\" [language]")
                return
            
            title = parts[0]
            content = parts[1]
            language = parts[2] if len(parts) > 2 else None
            
            doc_id = self.engine.add_document(title, content, language)
            print(f"Added document #{doc_id}")
            
        except Exception as e:
            print(f"Error adding document: {e}")
    
    def add_from_file(self, filepath: str):
        """Add documents from file"""
        try:
            count, elapsed = self.engine.add_from_file(filepath)
            print(f"Added {count} documents in {elapsed:.2f}s")
        except Exception as e:
            print(f"Error loading file: {e}")
    
    def search(self, action: str, query: str):
        """Search for documents"""
        if not query:
            print("Usage: s <query> or s/<lang> <query> or s/<n> <query>")
            return
        
        try:
            # Parse search options
            language = None
            top_k = 10
            
            if '/' in action:
                option = action.split('/')[1]
                if option.isdigit():
                    top_k = int(option)
                else:
                    language = option
            
            # Perform search
            start = time.time()
            results = self.engine.search(query, top_k=top_k, language=language)
            elapsed = time.time() - start
            
            # Display results
            print(f"\nFound {len(results)} results in {elapsed*1000:.1f}ms:")
            print("-" * 60)
            
            for i, doc in enumerate(results, 1):
                similarity = doc.get('similarity', 0)
                print(f"{i}. [{doc['id']}] {doc['title'][:50]} (sim: {similarity:.3f})")
                content_preview = doc['content'][:100].replace('\n', ' ')
                print(f"   {content_preview}...")
                if doc.get('language'):
                    print(f"   Language: {doc['language']}")
                print()
            
        except Exception as e:
            print(f"Search error: {e}")
    
    def delete_document(self, args: str):
        """Delete a document"""
        try:
            doc_id = int(args)
            if self.engine.delete_document(doc_id):
                print(f"Deleted document #{doc_id}")
            else:
                print(f"Document #{doc_id} not found")
        except ValueError:
            print("Usage: del <document_id>")
        except Exception as e:
            print(f"Error deleting document: {e}")
    
    def switch_model(self, model_name: str):
        """Switch embedding model"""
        if not model_name:
            print(f"Current model: {self.current_model}")
            return
        
        try:
            self.engine.switch_model(model_name)
            self.current_model = model_name
            print(f"Switched to model: {model_name}")
        except Exception as e:
            print(f"Error switching model: {e}")
    
    def list_models(self):
        """List available models"""
        models = EmbedderFactory.list_models()
        print(f"Available models: {', '.join(models)}")
        print(f"Current model: {self.current_model}")
    
    def benchmark(self):
        """Benchmark current model"""
        try:
            print(f"Benchmarking {self.current_model}...")
            stats = self.engine.benchmark()
            
            print(f"\nModel: {stats['model']}")
            print(f"Dimension: {stats['dimension']}")
            print(f"Embed time: {stats.get('embed_time_ms', 'N/A'):.1f}ms")
            if 'avg_search_time_ms' in stats:
                print(f"Search time: {stats['avg_search_time_ms']:.1f}ms")
            print(f"Cost per 1K tokens: ${stats['cost_per_1k']}")
            
        except Exception as e:
            print(f"Benchmark error: {e}")
    
    def compare_models(self, args: str):
        """Compare multiple models"""
        if not args:
            print("Usage: compare <model1> <model2> ...")
            return
        
        models = args.split()
        test_queries = ["이별의 아픔", "love and loss"]
        
        try:
            print(f"Comparing models: {', '.join(models)}")
            results = self.engine.compare_models(models, test_queries)
            
            # Display comparison table
            print("\nModel Comparison:")
            print("-" * 60)
            for model, stats in results.items():
                if 'error' in stats:
                    print(f"{model}: Error - {stats['error']}")
                else:
                    print(f"{model}:")
                    print(f"  Dimension: {stats.get('dimension', 'N/A')}")
                    print(f"  Embed time: {stats.get('embed_time_ms', 'N/A'):.1f}ms")
                    print(f"  Cost: ${stats.get('cost_per_1k', 'N/A')}")
            
        except Exception as e:
            print(f"Comparison error: {e}")
    
    def show_stats(self):
        """Show database statistics"""
        try:
            stats = self.engine.get_stats()
            
            print("\nDatabase Statistics:")
            print("-" * 40)
            print(f"Total documents: {stats['total_documents']}")
            
            if stats['documents_by_language']:
                print("\nDocuments by language:")
                for lang, count in stats['documents_by_language'].items():
                    print(f"  {lang or 'unspecified'}: {count}")
            
            if stats['embeddings_by_model']:
                print("\nEmbeddings by model:")
                for model, count in stats['embeddings_by_model'].items():
                    print(f"  {model}: {count}")
            
            print(f"\nCurrent model: {stats['current_model']}")
            print(f"Cache size: {stats['cache_size']}")
            print(f"Available models: {', '.join(stats['available_models'])}")
            
        except Exception as e:
            print(f"Error getting stats: {e}")
    
    def clear_cache(self):
        """Clear embedding cache"""
        self.engine.clear_cache()
        print("Cache cleared")
    
    def clear_embeddings(self, model: Optional[str]):
        """Clear embeddings for a model"""
        try:
            count = db.clear_embeddings(model)
            if model:
                print(f"Cleared {count} embeddings for model: {model}")
            else:
                print(f"Cleared all {count} embeddings")
        except Exception as e:
            print(f"Error clearing embeddings: {e}")
    
    def clear_all_documents(self):
        """Clear all documents with confirmation"""
        try:
            # Get current document count
            stats = db.get_stats()
            doc_count = stats['total_documents']
            
            if doc_count == 0:
                print("No documents to delete")
                return
            
            # Show warning and ask for confirmation
            print(f"\n⚠️  WARNING: This will permanently delete ALL {doc_count} documents!")
            print("This action cannot be undone.")
            confirmation = input("Type 'yes' to confirm deletion: ").strip().lower()
            
            if confirmation == 'yes':
                deleted_count = db.delete_all_documents()
                print(f"✅ Successfully deleted {deleted_count} documents")
                # Also clear the cache since all documents are gone
                self.engine.clear_cache()
                print("Cache cleared")
            else:
                print("❌ Deletion cancelled")
                
        except Exception as e:
            print(f"Error deleting all documents: {e}")
    
    def list_documents(self):
        """List all documents"""
        try:
            docs = db.get_all_documents()
            if not docs:
                print("No documents in database")
                return
            
            print(f"\nDocuments ({len(docs)} total):")
            print("-" * 60)
            for doc in docs:
                print(f"[{doc['id']}] {doc['title'][:50]}")
                if doc.get('language'):
                    print(f"     Language: {doc['language']}")
            
        except Exception as e:
            print(f"Error listing documents: {e}")
    
    def init_embeddings(self):
        """Generate missing embeddings for current model"""
        try:
            print(f"Generating embeddings for {self.current_model}...")
            count = self.engine.generate_missing_embeddings()
            print(f"Generated {count} embeddings")
        except Exception as e:
            print(f"Error generating embeddings: {e}")
    
    def run(self):
        """Main loop"""
        print("Semantic Search Terminal")
        print("Type 'help' for commands")
        print("-" * 40)
        
        while True:
            try:
                cmd = input(f"[{self.current_model}]> ")
                self.parse_command(cmd)
            except KeyboardInterrupt:
                print("\nUse 'q' to quit")
            except EOFError:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")

def main():
    """Main entry point"""
    terminal = InteractiveTerminal()
    terminal.run()

if __name__ == "__main__":
    main()
