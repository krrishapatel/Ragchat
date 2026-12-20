from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    embedding_model: str = "nomic-embed-text"
    chroma_persist_dir: str = "./data/chroma"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5

    # Re-rank retrieved chunks with BM25 blended into the vector score. Off by
    # default; see app/rerank.py and the eval numbers in the README.
    rerank: bool = False
    rerank_candidates: int = 20
    rerank_weight: float = 0.5
    max_file_size_mb: int = 50

    # Where `ragchat serve` binds. 127.0.0.1 rather than 0.0.0.0, because this
    # has no authentication of any kind and anyone who can reach the port can
    # read every ingested document. Set 0.0.0.0 deliberately if that is what you
    # want; the Docker image does, since there the port is what compose publishes.
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    model_config = {"env_prefix": "RAGCHAT_"}


settings = Settings()
