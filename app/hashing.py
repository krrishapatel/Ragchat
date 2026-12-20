"""An offline stand-in for a real embedding model.

Used by the tests, and by `ragchat eval --embedder hashing`, so retrieval can be
measured without a running Ollama. It is a bag of words hashed into a fixed
number of buckets, so it ranks by shared words and knows nothing about meaning.
Numbers measured with it say how the pipeline behaves, not how good
nomic-embed-text is.
"""

import hashlib

import numpy as np
from chromadb.api.types import EmbeddingFunction

DEFAULT_DIM = 64


class HashingEmbeddingFunction(EmbeddingFunction):
    """Bag of words hashed into `dim` buckets, then normalised.

    Deterministic and offline, and similar enough to a real embedding that cosine
    ranking puts the chunk sharing the most words with the question first.
    """

    def __init__(self, dim: int = DEFAULT_DIM):
        self.dim = dim

    def __call__(self, input):
        vectors = []
        for text in input:
            vector = np.zeros(self.dim, dtype=np.float32)
            for word in text.lower().split():
                bucket = int(hashlib.sha1(word.encode()).hexdigest(), 16) % self.dim
                vector[bucket] += 1.0
            norm = np.linalg.norm(vector)
            vectors.append(vector / norm if norm else vector)
        return vectors

    @staticmethod
    def name():
        return "hashing-test"

    def get_config(self):
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config):
        return HashingEmbeddingFunction(config.get("dim", DEFAULT_DIM))

    def default_space(self):
        return "cosine"

    def supported_spaces(self):
        return ["cosine", "l2", "ip"]
