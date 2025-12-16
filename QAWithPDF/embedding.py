from llama_index.core import VectorStoreIndex
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import Settings

import sys
from exception import customexception
from logger import logging

def download_gemini_embedding(model, document):
    """
    Downloads and initializes a Gemini Embedding model for vector embeddings.
    """
    try:
        logging.info("Initializing Global Settings for Gemini 2.5...")

        # 1. Set the LLM (Gemini 2.5 Flash passed from load_model)
        Settings.llm = model
        
        # 2. Configure Embedding Model
        # text-embedding-004 is the best match for Gemini 2.5
        Settings.embed_model = GeminiEmbedding(model_name="models/text-embedding-004")

        # 3. Configure Chunking
        Settings.node_parser = SentenceSplitter(chunk_size=800, chunk_overlap=20)
        
        logging.info("Creating Vector Store Index...")
        
        # 4. Create Index
        # (Settings are picked up automatically, no service_context needed)
        index = VectorStoreIndex.from_documents(document)
        
        # 5. Save to disk
        index.storage_context.persist()
        
        logging.info("Index created and persisted.")
        
        query_engine = index.as_query_engine()
        return query_engine

    except Exception as e:
        raise customexception(e, sys)