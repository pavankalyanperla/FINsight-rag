import os
import logging
from typing import Any
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


class EndeeClient:

    def __init__(self, auth_token=None, base_url=None):
        from endee import Endee
        token = auth_token or os.getenv("ENDEE_AUTH_TOKEN", "")
        self._client = Endee(token if token else "")
        host = os.getenv("ENDEE_HOST", "http://localhost")
        port = os.getenv("ENDEE_PORT", "8080")
        self._client.set_base_url(f"{host}:{port}/api/v1")
        self._indexes = {}

    def list_indexes(self):
        indexes = self._client.list_indexes()
        if indexes and hasattr(indexes[0], "name"):
            return [idx.name for idx in indexes]
        return [str(idx) for idx in indexes]

    def create_index(self, index_name, dim, distance="cosine"):
        from endee import Precision
        from endee.exceptions import ConflictException
        try:
            result = self._client.create_index(
                name=index_name,
                dimension=dim,
                space_type=distance,
                precision=Precision.FLOAT32,
            )
            logger.info("Created index '%s'", index_name)
            return result
        except ConflictException:
            logger.info("Index '%s' already exists, reusing it.", index_name)
            return None

    def delete_index(self, index_name):
        self._indexes.pop(index_name, None)
        return self._client.delete_index(index_name)

    def index_exists(self, index_name):
        try:
            return index_name in self.list_indexes()
        except Exception:
            return False

    def _get_index(self, index_name):
        if index_name not in self._indexes:
            self._indexes[index_name] = self._client.get_index(name=index_name)
        return self._indexes[index_name]

    def upsert(self, index_name, vectors):
        index = self._get_index(index_name)
        sdk_records = [
            {"id": v["id"], "vector": v["vector"], "meta": v.get("metadata", {})}
            for v in vectors
        ]
        return index.upsert(sdk_records)

    def search(self, index_name, query_vector, top_k=5, filters=None):
        index = self._get_index(index_name)
        results = index.query(vector=query_vector, top_k=top_k)
        hits = []
        for r in results:
            # Handle both object and dict style responses
            if hasattr(r, "__dict__"):
                d = r.__dict__
            elif hasattr(r, "_asdict"):
                d = r._asdict()
            else:
                d = dict(r) if not isinstance(r, dict) else r

            # Try every possible score field name
            score = (
                d.get("similarity") or
                d.get("score") or
                d.get("distance") or
                getattr(r, "similarity", None) or
                getattr(r, "score", None) or
                getattr(r, "distance", None) or
                0.0
            )
            hits.append({
                "id": d.get("id") or getattr(r, "id", ""),
                "score": float(score),
                "metadata": d.get("meta") or d.get("metadata") or getattr(r, "meta", {}),
            })
        return hits

    def ping(self):
        try:
            import requests
            host = os.getenv("ENDEE_HOST", "http://localhost")
            port = os.getenv("ENDEE_PORT", "8080")
            resp = requests.get(f"{host}:{port}/api/v1/health", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False