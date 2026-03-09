"""Embedding service with Vertex AI and local fallback."""

import logging

from src.config import settings
from src.vector.text_preprocessor import preprocess_for_embedding

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Generates text embeddings using Vertex AI or a local model."""

    def __init__(self):
        self._model = None
        self._local_model = None

        if settings.use_vertex_ai:
            self._init_vertex_ai()
        else:
            self._init_local()

    def _init_vertex_ai(self):
        """Initialize Vertex AI embedding model."""
        try:
            import vertexai
            from vertexai.language_models import TextEmbeddingModel

            vertexai.init(
                project=settings.gcp_project_id,
                location=settings.gcp_region,
            )
            self._model = TextEmbeddingModel.from_pretrained(
                settings.vertex_embedding_model
            )
            logger.info(
                f"Vertex AI embeddings initialized: {settings.vertex_embedding_model}"
            )
        except Exception as e:
            logger.warning(f"Vertex AI init failed: {e}. Falling back to local model.")
            self._init_local()

    def _init_local(self):
        """Initialize local sentence-transformers model as fallback."""
        try:
            from sentence_transformers import SentenceTransformer

            self._local_model = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("Local embedding model initialized: all-MiniLM-L6-v2")
        except ImportError:
            logger.error(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            )
            raise

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        if self._model:
            return 768  # Vertex AI text-embedding-004
        return 384  # all-MiniLM-L6-v2

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding for a single text.

        Args:
            text: The text to embed.

        Returns:
            Embedding vector as a list of floats.
        """
        text = preprocess_for_embedding(text)
        if self._model:
            return self._embed_vertex([text])[0]
        return self._embed_local([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed.

        Returns:
            List of embedding vectors.
        """
        if not texts:
            return []

        texts = [preprocess_for_embedding(t) for t in texts]

        if self._model:
            return self._embed_vertex(texts)
        return self._embed_local(texts)

    def _embed_vertex(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings using Vertex AI."""
        # Vertex AI has a batch limit of 250 texts
        all_embeddings = []
        batch_size = 250

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            embeddings = self._model.get_embeddings(batch)
            all_embeddings.extend([e.values for e in embeddings])

        return all_embeddings

    def _embed_local(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings using local sentence-transformers model."""
        embeddings = self._local_model.encode(texts, show_progress_bar=False)
        return [emb.tolist() for emb in embeddings]
