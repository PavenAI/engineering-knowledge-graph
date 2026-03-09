"""Centralized configuration for the Engineering Knowledge Graph platform."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Google Cloud Platform
    gcp_project_id: str = "your-gcp-project-id"
    gcp_region: str = "europe-west1"
    use_vertex_ai: bool = False

    # Vertex AI Models
    vertex_llm_model: str = "gemini-1.5-pro"
    vertex_embedding_model: str = "text-embedding-004"

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"

    # ChromaDB
    chroma_persist_dir: str = "./chroma_data"

    # Ingestion
    data_dir: str = "./data/sample_documents"
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 3005
    api_base_url: str = "http://localhost:3005"

    # Security
    api_key: str = ""  # Set via API_KEY env var; empty = no auth
    cors_allowed_origins: str = "http://localhost:3000,http://localhost:8501"  # Comma-separated

    # LangGraph
    enable_langgraph: bool = True
    langgraph_checkpointing: bool = True

    # Google Drive Watcher
    google_drive_enabled: bool = False
    google_drive_folder_ids: str = ""  # Comma-separated folder IDs
    google_drive_poll_interval_seconds: int = 60
    google_drive_credentials_path: str = "./credentials/service-account.json"

    # Retrieval — Hybrid Search
    enable_hybrid_search: bool = True
    bm25_weight: float = 0.4
    semantic_weight: float = 0.6

    # Retrieval — Re-ranking
    enable_reranking: bool = True
    retrieval_top_k: int = 20  # Initial over-fetch count for re-ranking input

    # Retrieval — Score Thresholding
    min_relevance_score: float = 0.3  # Threshold after re-ranking (cross-encoder scores)
    min_vector_score: float = 0.5  # Threshold for raw cosine similarity

    # Retrieval — Query Expansion
    enable_query_expansion: bool = True

    # Chunking
    use_structured_chunking: bool = True

    # Graph Integration
    graph_traversal_depth: int = 2  # 1 = direct neighbors only, 2 = 2-hop
    graph_max_neighbors: int = 10  # Max neighbors per entity in context

    # Slack Integration
    slack_enabled: bool = False
    slack_bot_token: str = ""  # xoxb-...
    slack_app_token: str = ""  # xapp-... (for Socket Mode)
    slack_signing_secret: str = ""
    slack_monitored_channels: str = ""  # Comma-separated channel IDs
    slack_channel_id: str = ""

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
