"""Local embedding backends.

Default: ``all-MiniLM-L6-v2`` (a sentence-transformers model) run with ONNX Runtime.
It gives sentence-transformers vectors without installing PyTorch. No API key and no
per-request cost; the model is downloaded once from Hugging Face.

Fallback: character n-gram TF-IDF. It needs no download, but it matches spelling,
not meaning, and the application says so when it is active.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Protocol

import numpy as np

from scopeguard.config import CACHE_DIR, Settings

log = logging.getLogger(__name__)


class EmbeddingUnavailable(RuntimeError):
    """The requested backend cannot be loaded."""


class Embedder(Protocol):
    model_id: str
    is_semantic: bool

    def fit(self, corpus: list[str]) -> None: ...

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one L2-normalised row per text."""


def _normalise_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class OnnxMiniLM:
    model_id = "all-MiniLM-L6-v2"
    is_semantic = True
    REPO = "sentence-transformers/all-MiniLM-L6-v2"
    REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
    FILES = {
        "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
        "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    }
    # The weights hash was checked against the file page on Hugging Face, so a mismatch
    # is refused. The tokenizer is already fixed by REVISION, so a mismatch only warns.
    STRICT = ("onnx/model.onnx",)
    MAX_TOKENS = 256

    def __init__(self, model_dir: str = "") -> None:
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            paths = self._local_files(model_dir) if model_dir else self._download()
            self._tokenizer = Tokenizer.from_file(str(paths["tokenizer.json"]))
            self._tokenizer.enable_truncation(self.MAX_TOKENS)
            self._tokenizer.enable_padding()
            options = ort.SessionOptions()
            options.log_severity_level = 3
            self._session = ort.InferenceSession(
                str(paths["onnx/model.onnx"]), options, providers=["CPUExecutionProvider"]
            )
            self._inputs = {i.name for i in self._session.get_inputs()}
        except EmbeddingUnavailable:
            raise
        except Exception as exc:  # download, file and runtime errors all mean "not available"
            raise EmbeddingUnavailable(f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}") from exc

    def _local_files(self, model_dir: str) -> dict[str, Path]:
        root = Path(model_dir).expanduser()
        paths = {name: root / name for name in self.FILES}
        missing = [name for name, path in paths.items() if not path.is_file()]
        if missing:
            raise EmbeddingUnavailable(f"SCOPEGUARD_MODEL_DIR is missing: {', '.join(missing)}")
        for name, path in paths.items():
            if _sha256(path) != self.FILES[name]:
                log.warning("%s differs from the pinned %s release; results may not match the report.", name, self.model_id)
        return paths

    def _download(self) -> dict[str, Path]:
        from huggingface_hub import hf_hub_download

        paths = {}
        for name, expected in self.FILES.items():
            path = Path(hf_hub_download(self.REPO, name, revision=self.REVISION))
            if _sha256(path) != expected:
                if name in self.STRICT:
                    raise EmbeddingUnavailable(f"Checksum mismatch for {name}; refusing to load it.")
                log.warning("%s does not match the recorded checksum (revision %s).", name, self.REVISION)
            paths[name] = path
        return paths

    def fit(self, corpus: list[str]) -> None:
        return None  # pretrained

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for start in range(0, len(texts), 32):
            batch = self._tokenizer.encode_batch(texts[start : start + 32])
            ids = np.array([e.ids for e in batch], dtype=np.int64)
            mask = np.array([e.attention_mask for e in batch], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            hidden = self._session.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0]
            weights = mask[..., None].astype(np.float32)
            vectors.append((hidden * weights).sum(axis=1) / weights.sum(axis=1))  # mean pooling
        return _normalise_rows(np.vstack(vectors).astype(np.float32))


class TfidfEmbedder:
    model_id = "tfidf-fallback"
    is_semantic = False

    def __init__(self) -> None:
        self._vectorizer = None

    def clone(self) -> "TfidfEmbedder":
        """The vocabulary comes from one blueprint, so each retriever needs its own copy."""
        return TfidfEmbedder()

    def fit(self, corpus: list[str]) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self._vectorizer.fit(corpus)

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._vectorizer is None:
            raise RuntimeError("TfidfEmbedder.fit must be called first")
        return _normalise_rows(self._vectorizer.transform(texts).toarray().astype(np.float32))


class CachedEmbedder:
    """Disk cache keyed by (model, text), so unchanged requirements are not re-embedded."""

    def __init__(self, inner: Embedder, cache_dir: Path = CACHE_DIR) -> None:
        self.inner = inner
        self.model_id = inner.model_id
        self.is_semantic = inner.is_semantic
        self._path = Path(cache_dir) / f"embeddings-{inner.model_id}.npz"
        self._cache: dict[str, np.ndarray] = {}
        self.hits = 0
        self.misses = 0
        if self._path.is_file():
            try:
                with np.load(self._path, allow_pickle=False) as data:
                    self._cache = dict(zip(data["keys"].tolist(), data["vectors"]))
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
                log.warning("Ignoring an unreadable embedding cache at %s", self._path)

    def fit(self, corpus: list[str]) -> None:
        self.inner.fit(corpus)

    def embed(self, texts: list[str], *, persist: bool = False) -> np.ndarray:
        keys = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        missing = [(k, t) for k, t in zip(keys, texts) if k not in self._cache]
        self.hits += len(texts) - len(missing)
        self.misses += len(missing)
        fresh: dict[str, np.ndarray] = {}
        if missing:
            vectors = self.inner.embed([t for _, t in missing])
            fresh = {k: v for (k, _), v in zip(missing, vectors)}
        result = np.vstack([self._cache[k] if k in self._cache else fresh[k] for k in keys])
        # Only requirement text is written to disk. Client requests stay in memory.
        if persist and fresh:
            self._cache.update(fresh)
            self._save()
        return result

    def _save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            handle, temporary = tempfile.mkstemp(dir=self._path.parent, suffix=".npz")
            os.close(handle)
            np.savez(temporary, keys=np.array(list(self._cache)), vectors=np.stack(list(self._cache.values())))
            os.replace(temporary, self._path)
        except OSError as exc:  # a read-only disk must not stop analysis
            log.warning("Could not write the embedding cache: %s", exc)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_embedder(settings: Settings) -> tuple[Embedder, str]:
    """Return (embedder, warning). The warning is empty unless a fallback is in use."""
    if settings.embedding_backend == "tfidf":
        return TfidfEmbedder(), ""
    try:
        return CachedEmbedder(OnnxMiniLM(settings.model_dir)), ""
    except EmbeddingUnavailable as exc:
        if settings.embedding_backend == "onnx":
            raise
        warning = (
            "The MiniLM embedding model could not be loaded, so ScopeGuard is using a lexical TF-IDF "
            f"fallback. Retrieval and decisions are weaker in this mode. Reason: {exc}"
        )
        log.warning(warning)
        return TfidfEmbedder(), warning
