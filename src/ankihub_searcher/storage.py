"""SQLite storage engine and model-scoped vector index for Smart Search.

Manages:
1. notes_content: extracted text and tags per note.
2. notes_fts: SQLite FTS5 table for fast BM25 full-text search.
3. note_embeddings: isolated embeddings per model_id, stored as packed float32 L2-normalized vectors.
4. run_history: records runs, filtered deck IDs, and exact newly_unsuspended_cids for safe rollbacks.
"""

from __future__ import annotations

import array
import ctypes
import json
import math
import os
import re
import sqlite3
import struct
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Generator, List, Optional, Sequence, Set, Tuple

_DB_LOCKS_GUARD = threading.Lock()
_DB_LOCKS: Dict[str, threading.RLock] = {}

_BLAS_INIT_LOCK = threading.Lock()
_BLAS_INITIALIZED = False
_CBLAS_SGEMM: Optional[Any] = None


def _load_accelerate_sgemm() -> Optional[Any]:
    """Loads Apple Accelerate cblas_sgemm via dyld shared cache on macOS (zero dependencies)."""
    global _BLAS_INITIALIZED, _CBLAS_SGEMM
    if _BLAS_INITIALIZED:
        return _CBLAS_SGEMM
    with _BLAS_INIT_LOCK:
        if _BLAS_INITIALIZED:
            return _CBLAS_SGEMM
        _BLAS_INITIALIZED = True
        if sys.platform != "darwin":
            _CBLAS_SGEMM = None
            return None
        try:
            accel = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
            fn = accel.cblas_sgemm
            fn.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_void_p,
                ctypes.c_int,
            ]
            fn.restype = None
            _CBLAS_SGEMM = fn
        except Exception:
            _CBLAS_SGEMM = None
        return _CBLAS_SGEMM


@dataclass
class _CachedEmbeddingMatrix:
    signature: Tuple[int, int, int]
    nids: List[int]
    dim: int
    raw_bytes: bytes
    nid_to_idx: Dict[int, int]
    np_matrix: Optional[Any] = None


_MATRIX_CACHE_GUARD = threading.Lock()
_MATRIX_CACHE: Dict[Tuple[str, str], _CachedEmbeddingMatrix] = {}
_MAX_MATRIX_CACHE_ENTRIES = 2

_MOD_MAP_CACHE_GUARD = threading.Lock()
_MOD_MAP_CACHE: Dict[str, Tuple[Tuple[int, int], Dict[int, Tuple[int, str]]]] = {}


def invalidate_embedding_cache(db_path: str, model_id: Optional[str] = None) -> None:
    """Clears in-RAM embedding matrix cache for db_path (all models or a specific model)."""
    key_path = db_path if db_path == ":memory:" else os.path.abspath(db_path)
    with _MATRIX_CACHE_GUARD:
        to_del = [
            k
            for k in _MATRIX_CACHE
            if k[0] == key_path and (model_id is None or k[1] == model_id)
        ]
        for k in to_del:
            _MATRIX_CACHE.pop(k, None)


def invalidate_notes_mod_cache(db_path: str) -> None:
    """Clears in-RAM stored notes mod map cache for db_path."""
    key_path = db_path if db_path == ":memory:" else os.path.abspath(db_path)
    with _MOD_MAP_CACHE_GUARD:
        _MOD_MAP_CACHE.pop(key_path, None)


def _get_db_lock(db_path: str) -> threading.RLock:
    key = db_path if db_path == ":memory:" else os.path.abspath(db_path)
    with _DB_LOCKS_GUARD:
        lock = _DB_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _DB_LOCKS[key] = lock
        return lock

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False


@dataclass
class RunRecord:
    """Represents a search run that created a filtered deck."""

    run_id: str
    created_at: int
    deck_name: str
    filtered_did: int
    source_decks: List[str]
    unit_title: str
    unit_preview: str
    total_matched_cids: List[int]
    newly_unsuspended_cids: List[int]
    rolled_back: int = 0
    already_active_cids: List[int] = field(default_factory=list)
    concept_coverage: List[Dict[str, Any]] = field(default_factory=list)
    unit_error: str = ""
    profile: str = ""
    search_id: str = ""


def normalize_l2(vec: Sequence[float]) -> List[float]:
    """Normalizes vector to unit L2 norm."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm < 1e-12:
        return [0.0] * len(vec)
    return [float(x / norm) for x in vec]


def pack_vector(vec: Sequence[float]) -> bytes:
    """Packs a float vector into a little-endian float32 byte blob."""
    norm_vec = normalize_l2(vec)
    return struct.pack(f"<{len(norm_vec)}f", *norm_vec)


def unpack_vector(blob: bytes, dim: int) -> List[float]:
    """Unpacks a little-endian float32 byte blob into a list of floats."""
    return list(struct.unpack(f"<{dim}f", blob))


# Short list of English and Italian stopwords discarded during FTS lexical search
_FTS_STOPWORDS = {
    # English
    "a", "an", "the", "and", "or", "but", "if", "of", "at", "by", "for", "with",
    "about", "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over",
    "under", "again", "further", "then", "once", "here", "there", "when", "where",
    "why", "how", "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too",
    "very", "can", "will", "just", "don", "should", "now", "are", "is", "was", "were",
    # Italian
    "il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "di", "da", "con",
    "su", "per", "tra", "fra", "ed", "del", "dello", "della", "dei", "degli",
    "delle", "al", "allo", "alla", "ai", "agli", "alle", "dal", "dallo", "dalla",
    "dai", "dagli", "dalle", "nel", "nello", "nella", "nei", "negli", "nelle",
    "sul", "sullo", "sulla", "sui", "sugli", "sulle", "che", "non", "si", "ma",
    "anche", "come", "piu", "sono", "sia", "era", "stato", "stata", "stati", "state",
}


class SearchDatabase:
    """Thread-safe SQLite database manager for Smart Search."""

    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            # Default to <addon_dir>/user_files/smart_search.db
            base_dir = os.path.dirname(os.path.abspath(__file__))
            user_files = os.path.join(base_dir, "user_files")
            os.makedirs(user_files, exist_ok=True)
            db_path = os.path.join(user_files, "smart_search.db")

            # Automatic migration: if smart_search.db does not exist, check legacy ankihub_searcher.db
            legacy_path = os.path.join(user_files, "ankihub_searcher.db")
            if not os.path.exists(db_path) and os.path.exists(legacy_path):
                self._migrate_legacy_db(legacy_path, db_path)

        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._write_lock = _get_db_lock(self.db_path)
        self._init_db()

    @staticmethod
    def _migrate_legacy_db(legacy_path: str, new_path: str) -> None:
        """Migrates legacy ankihub_searcher.db to smart_search.db preserving WAL state."""
        try:
            try:
                conn = sqlite3.connect(legacy_path)
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                conn.close()
            except Exception:
                pass
            os.rename(legacy_path, new_path)
            for suffix in ("-wal", "-shm"):
                old_file = legacy_path + suffix
                new_file = new_path + suffix
                if os.path.exists(old_file):
                    try:
                        os.rename(old_file, new_file)
                    except Exception:
                        pass
        except Exception as e:
            print(f"[SmartSearch] Warning: failed to migrate legacy database: {e}")

    @contextmanager
    def _get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._write_lock:
            with self._get_connection() as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                # 1. Notes content table
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS notes_content (
                        nid INTEGER PRIMARY KEY,
                        mid INTEGER NOT NULL,
                        note_mod INTEGER NOT NULL,
                        content_hash TEXT NOT NULL,
                        clean_text TEXT NOT NULL,
                        clean_tags TEXT NOT NULL
                    )
                    """
                )

                # 2. Virtual FTS5 table (explicitly aligned with rowid = nid for fast updates/deletes)
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                        nid UNINDEXED,
                        clean_text,
                        clean_tags,
                        tokenize='unicode61'
                    )
                    """
                )

                # 3. Model-scoped embeddings table
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS note_embeddings (
                        nid INTEGER NOT NULL,
                        model_id TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        dim INTEGER NOT NULL,
                        vector_blob BLOB NOT NULL,
                        PRIMARY KEY (nid, model_id)
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_embeddings_model ON note_embeddings(model_id)"
                )

                # 4. Run history table
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS run_history (
                        run_id TEXT PRIMARY KEY,
                        created_at INTEGER NOT NULL,
                        deck_name TEXT NOT NULL,
                        filtered_did INTEGER,
                        source_decks_json TEXT NOT NULL,
                        unit_title TEXT NOT NULL,
                        unit_preview TEXT NOT NULL,
                        total_matched_cids_json TEXT NOT NULL,
                        newly_unsuspended_cids_json TEXT NOT NULL,
                        rolled_back INTEGER DEFAULT 0,
                        already_active_cids_json TEXT DEFAULT '[]',
                        concept_coverage_json TEXT DEFAULT '[]',
                        unit_error TEXT DEFAULT '',
                        profile TEXT NOT NULL DEFAULT '',
                        search_id TEXT NOT NULL DEFAULT ''
                    )
                    """
                )
                # Seamless schema migration for pre-0.1.1 / pre-0.3.0 / pre-0.4.0 databases
                cur = conn.cursor()
                cur.execute("PRAGMA table_info(run_history)")
                existing_cols = {row["name"] for row in cur.fetchall()}
                if "already_active_cids_json" not in existing_cols:
                    conn.execute("ALTER TABLE run_history ADD COLUMN already_active_cids_json TEXT DEFAULT '[]'")
                if "concept_coverage_json" not in existing_cols:
                    conn.execute("ALTER TABLE run_history ADD COLUMN concept_coverage_json TEXT DEFAULT '[]'")
                if "unit_error" not in existing_cols:
                    conn.execute("ALTER TABLE run_history ADD COLUMN unit_error TEXT DEFAULT ''")
                if "profile" not in existing_cols:
                    conn.execute("ALTER TABLE run_history ADD COLUMN profile TEXT NOT NULL DEFAULT ''")
                if "search_id" not in existing_cols:
                    conn.execute("ALTER TABLE run_history ADD COLUMN search_id TEXT NOT NULL DEFAULT ''")

                # One-time FTS5 alignment migration: ensure notes_fts.rowid == notes_content.nid
                # so DELETE FROM notes_fts WHERE rowid = ? is O(log N) instead of full-table scan.
                user_version = int(cur.execute("PRAGMA user_version").fetchone()[0])
                if user_version < 2:
                    has_misaligned = cur.execute("SELECT 1 FROM notes_fts WHERE rowid != nid LIMIT 1").fetchone() is not None
                    content_cnt = int(cur.execute("SELECT COUNT(*) FROM notes_content").fetchone()[0])
                    fts_cnt = int(cur.execute("SELECT COUNT(*) FROM notes_fts").fetchone()[0])
                    if has_misaligned or (content_cnt > 0 and fts_cnt != content_cnt):
                        conn.execute("DELETE FROM notes_fts")
                        conn.execute(
                            """
                            INSERT INTO notes_fts (rowid, nid, clean_text, clean_tags)
                            SELECT nid, nid, clean_text, clean_tags FROM notes_content
                            """
                        )
                    conn.execute("PRAGMA user_version = 2")

                # 5. Persistent cache for LLM keyword translations
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS keyword_translations_cache (
                        src_kw_norm TEXT NOT NULL,
                        context_key TEXT NOT NULL,
                        chat_model TEXT NOT NULL,
                        translated_en TEXT NOT NULL,
                        updated_at INTEGER NOT NULL,
                        PRIMARY KEY (src_kw_norm, context_key, chat_model)
                    )
                    """
                )

                conn.commit()

    # ---------------- Note Content & FTS Operations ----------------

    def upsert_notes_content_batch(
        self,
        notes_data: List[Tuple[int, int, int, str, str, str]],
    ) -> None:
        """Batch upserts (nid, mid, note_mod, content_hash, clean_text, clean_tags)

        and updates FTS5 table.
        """
        if not notes_data:
            return

        with self._write_lock:
            with self._get_connection() as conn:
                # Upsert into notes_content
                conn.executemany(
                    """
                    INSERT INTO notes_content (nid, mid, note_mod, content_hash, clean_text, clean_tags)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(nid) DO UPDATE SET
                        mid=excluded.mid,
                        note_mod=excluded.note_mod,
                        content_hash=excluded.content_hash,
                        clean_text=excluded.clean_text,
                        clean_tags=excluded.clean_tags
                    """,
                    notes_data,
                )

                # Delete old FTS entries by integer rowid (= nid), then insert with explicit rowid
                nids = [(int(x[0]),) for x in notes_data]
                conn.executemany("DELETE FROM notes_fts WHERE rowid = ?", nids)

                fts_data = [(int(x[0]), int(x[0]), x[4], x[5]) for x in notes_data]
                conn.executemany(
                    "INSERT INTO notes_fts (rowid, nid, clean_text, clean_tags) VALUES (?, ?, ?, ?)",
                    fts_data,
                )
                conn.commit()
        invalidate_notes_mod_cache(self.db_path)

    def update_notes_mod_batch(self, mod_updates: List[Tuple[int, int]]) -> None:
        """Updates only note_mod for notes whose cleaned content_hash did not change."""
        if not mod_updates:
            return
        with self._write_lock:
            with self._get_connection() as conn:
                conn.executemany(
                    "UPDATE notes_content SET note_mod = ? WHERE nid = ?",
                    [(int(mod), int(nid)) for nid, mod in mod_updates],
                )
                conn.commit()
        invalidate_notes_mod_cache(self.db_path)

    def get_stored_notes_mod_map(self) -> Dict[int, Tuple[int, str]]:
        """Returns {nid: (note_mod, content_hash)} for fast incremental checks (cached in RAM)."""
        if self.db_path == ":memory:":
            with self._get_connection() as conn:
                cur = conn.cursor()
                cur.execute("SELECT nid, note_mod, content_hash FROM notes_content")
                return {row["nid"]: (row["note_mod"], row["content_hash"]) for row in cur.fetchall()}

        key_path = os.path.abspath(self.db_path)
        with self._get_connection() as conn:
            cur = conn.cursor()
            srow = cur.execute(
                "SELECT COUNT(*), COALESCE(MAX(note_mod), 0) FROM notes_content"
            ).fetchone()
            sig = (int(srow[0]), int(srow[1]))
            if sig[0] == 0:
                invalidate_notes_mod_cache(self.db_path)
                return {}
            with _MOD_MAP_CACHE_GUARD:
                cached = _MOD_MAP_CACHE.get(key_path)
                if cached is not None and cached[0] == sig:
                    return dict(cached[1])
            cur.execute("SELECT nid, note_mod, content_hash FROM notes_content")
            mod_map = {row["nid"]: (row["note_mod"], row["content_hash"]) for row in cur.fetchall()}

        with _MOD_MAP_CACHE_GUARD:
            if len(_MOD_MAP_CACHE) >= 2 and key_path not in _MOD_MAP_CACHE:
                _MOD_MAP_CACHE.pop(next(iter(_MOD_MAP_CACHE)))
            _MOD_MAP_CACHE[key_path] = (sig, mod_map)
        return dict(mod_map)

    def classify_notes_for_indexing(
        self,
        notes_meta: Dict[int, Tuple[int, str]],
        active_model_id: str,
    ) -> Tuple[List[int], List[int], List[Tuple[int, int]]]:
        """Classifies target notes against stored DB records.

        notes_meta: {nid: (note_mod, content_hash)}
        Returns:
            (needs_text_nids, needs_embedding_nids, mod_only_updates)
            where mod_only_updates is [(nid, cur_mod), ...] for notes whose mod changed
            without affecting clean_text/clean_tags content_hash.
        """
        if not notes_meta:
            return [], [], []

        with self._get_connection() as conn:
            all_target_nids = list(notes_meta.keys())
            cur = conn.cursor()
            cur.execute("SELECT nid, note_mod, content_hash FROM notes_content")
            stored_content = {row["nid"]: (row["note_mod"], row["content_hash"]) for row in cur.fetchall()}

            cur.execute(
                "SELECT nid, content_hash FROM note_embeddings WHERE model_id = ?",
                (active_model_id,),
            )
            stored_embeddings = {row["nid"]: row["content_hash"] for row in cur.fetchall()}

        needs_text: List[int] = []
        needs_embedding: List[int] = []
        mod_only_updates: List[Tuple[int, int]] = []

        for nid in all_target_nids:
            cur_mod, cur_hash = notes_meta[nid]
            embed_stale = (nid not in stored_embeddings) or (stored_embeddings[nid] != cur_hash)

            if nid not in stored_content:
                needs_text.append(nid)
                if embed_stale:
                    needs_embedding.append(nid)
                continue

            saved_mod, saved_hash = stored_content[nid]
            if saved_hash != cur_hash:
                needs_text.append(nid)
            elif saved_mod != cur_mod:
                mod_only_updates.append((nid, cur_mod))

            if embed_stale:
                needs_embedding.append(nid)

        return needs_text, needs_embedding, mod_only_updates

    def get_notes_needing_indexing(
        self,
        notes_meta: Dict[int, Tuple[int, str]],
        active_model_id: str,
    ) -> Tuple[List[int], List[int]]:
        """Compares target notes with stored DB records.

        notes_meta: {nid: (note_mod, content_hash)}
        Returns:
            (needs_text_nids, needs_embedding_nids)
        """
        needs_text, needs_embedding, _ = self.classify_notes_for_indexing(notes_meta, active_model_id)
        return needs_text, needs_embedding

    def get_notes_content(self, nids: Sequence[int]) -> Dict[int, Dict[str, Any]]:
        """Retrieves clean_text, clean_tags, content_hash for given nids."""
        if not nids:
            return {}

        results: Dict[int, Dict[str, Any]] = {}
        with self._get_connection() as conn:
            # Query in chunks if nids list is large
            chunk_size = 900
            for i in range(0, len(nids), chunk_size):
                chunk = nids[i : i + chunk_size]
                placeholders = ",".join("?" * len(chunk))
                cur = conn.cursor()
                cur.execute(
                    f"SELECT nid, mid, note_mod, content_hash, clean_text, clean_tags FROM notes_content WHERE nid IN ({placeholders})",
                    chunk,
                )
                for row in cur.fetchall():
                    results[row["nid"]] = {
                        "nid": row["nid"],
                        "mid": row["mid"],
                        "note_mod": row["note_mod"],
                        "content_hash": row["content_hash"],
                        "clean_text": row["clean_text"],
                        "clean_tags": row["clean_tags"],
                    }
        return results

    # ---------------- Embeddings Operations ----------------

    def save_embeddings_batch(
        self,
        embeddings_data: List[Tuple[int, str, str, int, Sequence[float]]],
    ) -> None:
        """Batch saves embeddings.

        Each item is: (nid, model_id, content_hash, dim, vector)
        Vectors are L2-normalized and packed into binary blobs.
        """
        if not embeddings_data:
            return

        packed_records = []
        for nid, model_id, content_hash, dim, vec in embeddings_data:
            blob = pack_vector(vec)
            packed_records.append((nid, model_id, content_hash, dim, blob))

        with self._write_lock:
            with self._get_connection() as conn:
                conn.executemany(
                    """
                    INSERT INTO note_embeddings (nid, model_id, content_hash, dim, vector_blob)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(nid, model_id) DO UPDATE SET
                        content_hash=excluded.content_hash,
                        dim=excluded.dim,
                        vector_blob=excluded.vector_blob
                    """,
                    packed_records,
                )
                conn.commit()
        invalidate_embedding_cache(self.db_path)

    def load_embeddings_for_notes(
        self,
        nids: Optional[Sequence[int]],
        model_id: str,
    ) -> Tuple[List[int], Any, int]:
        """Loads vectors for given nids (or all if nids is None) for model_id.

        Returns (nid_list, matrix_or_list, dim).
        If numpy is available, matrix_or_list is np.ndarray of shape (N, dim).
        Otherwise, it is a list of unpacked float lists.
        """
        with self._get_connection() as conn:
            cur = conn.cursor()
            if nids is None:
                cur.execute(
                    "SELECT nid, dim, vector_blob FROM note_embeddings WHERE model_id = ?",
                    (model_id,),
                )
                rows = cur.fetchall()
            else:
                if not nids:
                    empty_res = [] if (not HAS_NUMPY or np is None) else np.empty((0, 0), dtype=np.float32)
                    return [], empty_res, 0
                if len(nids) <= 900:
                    placeholders = ",".join("?" * len(nids))
                    cur.execute(
                        f"SELECT nid, dim, vector_blob FROM note_embeddings WHERE model_id = ? AND nid IN ({placeholders})",
                        [model_id, *nids],
                    )
                    rows = cur.fetchall()
                else:
                    # Avoid SQLite SQLITE_MAX_VARIABLE_NUMBER limit when nids has 20,000+ notes
                    candidate_set = set(nids)
                    cur.execute(
                        "SELECT nid, dim, vector_blob FROM note_embeddings WHERE model_id = ?",
                        (model_id,),
                    )
                    rows = [r for r in cur.fetchall() if r["nid"] in candidate_set]

        if not rows:
            empty_res = [] if (not HAS_NUMPY or np is None) else np.empty((0, 0), dtype=np.float32)
            return [], empty_res, 0

        nid_list: List[int] = []
        dim = rows[0]["dim"]

        if HAS_NUMPY and np is not None:
            n_rows = len(rows)
            matrix = np.empty((n_rows, dim), dtype=np.float32)
            for idx, r in enumerate(rows):
                nid_list.append(r["nid"])
                matrix[idx] = np.frombuffer(r["vector_blob"], dtype=np.float32)
            return nid_list, matrix, dim
        else:
            vectors: List[List[float]] = []
            for r in rows:
                nid_list.append(r["nid"])
                vectors.append(unpack_vector(r["vector_blob"], dim))
            return nid_list, vectors, dim

    def compute_similarities_from_loaded(
        self,
        nid_list: Sequence[int],
        vecs: Any,
        query_vec: Sequence[float],
        force_pure_python: bool = False,
    ) -> List[Tuple[int, float]]:
        """Computes cosine similarity against pre-loaded vectors without re-querying SQLite."""
        if not nid_list:
            return []

        norm_q = normalize_l2(query_vec)
        use_np = HAS_NUMPY and np is not None and not force_pure_python

        if use_np and isinstance(vecs, getattr(np, "ndarray", ())):
            q_arr = np.array(norm_q, dtype=np.float32)
            scores = np.dot(vecs, q_arr)
            results = [(nid_list[i], float(scores[i])) for i in range(len(nid_list))]
        else:
            if HAS_NUMPY and np is not None and isinstance(vecs, getattr(np, "ndarray", ())):
                vec_list = [v.tolist() for v in vecs]
            else:
                vec_list = vecs

            results = []
            for i, vec in enumerate(vec_list):
                sim = sum(a * b for a, b in zip(vec, norm_q))
                results.append((nid_list[i], float(sim)))

        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def batch_cosine_similarity(
        self,
        candidate_nids: Optional[Sequence[int]],
        model_id: str,
        query_vec: Sequence[float],
        force_pure_python: bool = False,
    ) -> List[Tuple[int, float]]:
        """Computes cosine similarity between query_vec and candidate notes.

        Returns list of (nid, similarity_score) sorted descending by score.
        """
        if not force_pure_python:
            batch_hits, _ = self.compute_similarities_matrix_batch(
                model_id=model_id,
                query_vecs=[query_vec],
                candidate_nids=candidate_nids,
                min_score=-2.0,
                keep_top1_if_empty=False,
                force_pure_python=False,
            )
            return batch_hits[0] if batch_hits else []
        nid_list, vecs, _ = self.load_embeddings_for_notes(candidate_nids, model_id)
        return self.compute_similarities_from_loaded(
            nid_list=nid_list,
            vecs=vecs,
            query_vec=query_vec,
            force_pure_python=True,
        )

    def _get_cached_matrix(self, model_id: str) -> Optional[_CachedEmbeddingMatrix]:
        """Returns cached contiguous float32 embedding matrix for model_id, reloading if DB changed."""
        if self.db_path == ":memory:":
            return None
        key_path = os.path.abspath(self.db_path)
        cache_key = (key_path, model_id)

        with self._get_connection() as conn:
            cur = conn.cursor()
            row = cur.execute(
                "SELECT COUNT(*), COALESCE(SUM(LENGTH(vector_blob)), 0), COALESCE(MAX(rowid), 0) "
                "FROM note_embeddings WHERE model_id = ?",
                (model_id,),
            ).fetchone()
            sig = (int(row[0]), int(row[1]), int(row[2]))
            if sig[0] == 0:
                invalidate_embedding_cache(self.db_path, model_id)
                return None

            with _MATRIX_CACHE_GUARD:
                cached = _MATRIX_CACHE.get(cache_key)
                if cached is not None and cached.signature == sig:
                    return cached

            rows = cur.execute(
                "SELECT nid, dim, vector_blob FROM note_embeddings WHERE model_id = ?",
                (model_id,),
            ).fetchall()

        if not rows:
            return None

        dim = int(rows[0]["dim"])
        nids = [int(r["nid"]) for r in rows]
        raw_bytes = b"".join(r["vector_blob"] for r in rows)
        nid_to_idx = {nid: idx for idx, nid in enumerate(nids)}
        entry = _CachedEmbeddingMatrix(
            signature=sig,
            nids=nids,
            dim=dim,
            raw_bytes=raw_bytes,
            nid_to_idx=nid_to_idx,
            np_matrix=None,
        )

        with _MATRIX_CACHE_GUARD:
            if len(_MATRIX_CACHE) >= _MAX_MATRIX_CACHE_ENTRIES and cache_key not in _MATRIX_CACHE:
                _MATRIX_CACHE.pop(next(iter(_MATRIX_CACHE)))
            _MATRIX_CACHE[cache_key] = entry
        return entry

    def get_embeddings_by_nids(
        self,
        nids: Sequence[int],
        model_id: str,
    ) -> Dict[int, List[float]]:
        """Reads vectors for specific nids using RAM cache if warm, else targeted SQL lookup."""
        unique_nids = list({int(n) for n in nids})
        if not unique_nids:
            return {}

        if self.db_path != ":memory:":
            key_path = os.path.abspath(self.db_path)
            with _MATRIX_CACHE_GUARD:
                cached = _MATRIX_CACHE.get((key_path, model_id))
            if cached is not None:
                dim = cached.dim
                row_bytes = dim * 4
                fmt = f"<{dim}f"
                out: Dict[int, List[float]] = {}
                all_found = True
                for nid in unique_nids:
                    idx = cached.nid_to_idx.get(nid)
                    if idx is None:
                        all_found = False
                        break
                    off = idx * row_bytes
                    out[nid] = list(struct.unpack_from(fmt, cached.raw_bytes, off))
                if all_found:
                    return out

        out_sql: Dict[int, List[float]] = {}
        with self._get_connection() as conn:
            cur = conn.cursor()
            for i in range(0, len(unique_nids), 900):
                chunk = unique_nids[i : i + 900]
                ph = ",".join("?" * len(chunk))
                cur.execute(
                    f"SELECT nid, dim, vector_blob FROM note_embeddings WHERE model_id = ? AND nid IN ({ph})",
                    [model_id, *chunk],
                )
                for r in cur.fetchall():
                    out_sql[int(r["nid"])] = unpack_vector(r["vector_blob"], int(r["dim"]))
        return out_sql

    def compute_similarities_matrix_batch(
        self,
        model_id: str,
        query_vecs: Sequence[Sequence[float]],
        candidate_nids: Optional[Sequence[int]] = None,
        min_score: float = -2.0,
        keep_top1_if_empty: bool = False,
        force_pure_python: bool = False,
    ) -> Tuple[List[List[Tuple[int, float]]], int]:
        """Computes dense cosine similarities for multiple query vectors in one native BLAS pass.

        Uses cached float32 matrix in RAM + Apple Accelerate cblas_sgemm on macOS,
        falling back to numpy or pure Python when unavailable.

        Returns:
            (per_query_hits, candidate_embedding_count)
        """
        if not query_vecs:
            return [], 0
        if candidate_nids is not None and len(candidate_nids) == 0:
            return [[] for _ in query_vecs], 0

        matrix = self._get_cached_matrix(model_id)
        if matrix is None:
            return [[] for _ in query_vecs], 0

        n_rows = len(matrix.nids)
        dim = matrix.dim
        k_queries = len(query_vecs)

        cand_set: Optional[Set[int]] = None
        cand_count = n_rows
        if candidate_nids is not None:
            cand_set = {int(n) for n in candidate_nids}
            cand_count = sum(1 for nid in cand_set if nid in matrix.nid_to_idx)
            if cand_count == 0:
                return [[] for _ in query_vecs], 0

        norm_queries = [normalize_l2(q) for q in query_vecs]
        cblas_sgemm = None if force_pure_python else _load_accelerate_sgemm()

        results: List[List[Tuple[int, float]]] = []

        if cblas_sgemm is not None:
            q_bytes = b"".join(struct.pack(f"<{dim}f", *q) for q in norm_queries)
            out_arr = array.array("f", b"\x00" * (4 * k_queries * n_rows))
            out_ptr, _ = out_arr.buffer_info()
            # Row-major: C (K x N) = Q (K x D) @ A^T (D x N)
            cblas_sgemm(
                101,  # CblasRowMajor
                111,  # CblasNoTrans
                112,  # CblasTrans
                k_queries,
                n_rows,
                dim,
                1.0,
                q_bytes,
                dim,
                matrix.raw_bytes,
                dim,
                0.0,
                out_ptr,
                n_rows,
            )

            use_sparse_indices = (cand_set is not None) and (len(cand_set) < n_rows // 4)
            cand_indices = (
                [matrix.nid_to_idx[n] for n in cand_set if n in matrix.nid_to_idx]
                if use_sparse_indices and cand_set is not None
                else None
            )

            for q_i in range(k_queries):
                off = q_i * n_rows
                hits: List[Tuple[int, float]] = []
                best_nid: Optional[int] = None
                best_val = -2.0

                if cand_indices is not None:
                    for idx in cand_indices:
                        s = out_arr[off + idx]
                        nid = matrix.nids[idx]
                        if s > best_val:
                            best_val = s
                            best_nid = nid
                        if s >= min_score:
                            hits.append((nid, s))
                elif cand_set is not None:
                    row_scores = out_arr[off : off + n_rows]
                    for idx, s in enumerate(row_scores):
                        nid = matrix.nids[idx]
                        if nid not in cand_set:
                            continue
                        if s > best_val:
                            best_val = s
                            best_nid = nid
                        if s >= min_score:
                            hits.append((nid, s))
                else:
                    row_scores = out_arr[off : off + n_rows]
                    for idx, s in enumerate(row_scores):
                        if s > best_val:
                            best_val = s
                            best_nid = matrix.nids[idx]
                        if s >= min_score:
                            hits.append((matrix.nids[idx], s))

                if not hits and keep_top1_if_empty and best_nid is not None:
                    hits.append((best_nid, best_val))
                else:
                    hits.sort(key=lambda x: x[1], reverse=True)
                results.append(hits)

            return results, cand_count

        if HAS_NUMPY and np is not None and not force_pure_python:
            if matrix.np_matrix is None:
                matrix.np_matrix = np.frombuffer(matrix.raw_bytes, dtype=np.float32).reshape(n_rows, dim)
            q_mat = np.array(norm_queries, dtype=np.float32)
            scores_mat = q_mat @ matrix.np_matrix.T
            for q_i in range(k_queries):
                row_scores = scores_mat[q_i]
                hits = []
                best_nid = None
                best_val = -2.0
                for idx in range(n_rows):
                    nid = matrix.nids[idx]
                    if cand_set is not None and nid not in cand_set:
                        continue
                    s = float(row_scores[idx])
                    if s > best_val:
                        best_val = s
                        best_nid = nid
                    if s >= min_score:
                        hits.append((nid, s))
                if not hits and keep_top1_if_empty and best_nid is not None:
                    hits.append((best_nid, best_val))
                else:
                    hits.sort(key=lambda x: x[1], reverse=True)
                results.append(hits)
            return results, cand_count

        # Pure-Python fallback
        fmt = f"<{dim}f"
        row_bytes = dim * 4
        target_indices = (
            [i for i, nid in enumerate(matrix.nids) if nid in cand_set]
            if cand_set is not None
            else list(range(n_rows))
        )
        per_q_hits: List[List[Tuple[int, float]]] = [[] for _ in range(k_queries)]
        best_nids: List[Optional[int]] = [None] * k_queries
        best_vals: List[float] = [-2.0] * k_queries

        for idx in target_indices:
            nid = matrix.nids[idx]
            vec = struct.unpack_from(fmt, matrix.raw_bytes, idx * row_bytes)
            for q_i, nq in enumerate(norm_queries):
                s = sum(a * b for a, b in zip(vec, nq))
                if s > best_vals[q_i]:
                    best_vals[q_i] = s
                    best_nids[q_i] = nid
                if s >= min_score:
                    per_q_hits[q_i].append((nid, float(s)))

        for q_i in range(k_queries):
            if not per_q_hits[q_i] and keep_top1_if_empty and best_nids[q_i] is not None:
                per_q_hits[q_i].append((best_nids[q_i], best_vals[q_i]))
            else:
                per_q_hits[q_i].sort(key=lambda x: x[1], reverse=True)
        return per_q_hits, cand_count

    # ---------------- Keyword Translation Cache Operations ----------------

    def get_cached_keyword_translations(
        self,
        keys: Sequence[Tuple[str, str]],
        chat_model: str,
    ) -> Dict[Tuple[str, str], str]:
        """Retrieves cached English translations for (kw_lower, context_lower) pairs."""
        if not keys or not chat_model:
            return {}
        out: Dict[Tuple[str, str], str] = {}
        unique_kws = list({kw for kw, _ in keys if kw})
        if not unique_kws:
            return {}
        wanted = set(keys)
        with self._get_connection() as conn:
            cur = conn.cursor()
            for i in range(0, len(unique_kws), 900):
                chunk = unique_kws[i : i + 900]
                ph = ",".join("?" * len(chunk))
                cur.execute(
                    f"SELECT src_kw_norm, context_key, translated_en "
                    f"FROM keyword_translations_cache "
                    f"WHERE chat_model = ? AND src_kw_norm IN ({ph})",
                    [chat_model, *chunk],
                )
                for row in cur.fetchall():
                    k = (row["src_kw_norm"], row["context_key"])
                    if k in wanted and row["translated_en"]:
                        out[k] = row["translated_en"]
        return out

    def save_cached_keyword_translations(
        self,
        entries: Sequence[Tuple[str, str, str, str]],
    ) -> None:
        """Saves (src_kw_norm, context_key, chat_model, translated_en) entries."""
        if not entries:
            return
        now = int(time.time())
        rows = [
            (kw.strip().lower(), ctx.strip().lower(), model.strip(), en.strip(), now)
            for kw, ctx, model, en in entries
            if kw.strip() and model.strip() and en.strip()
        ]
        if not rows:
            return
        with self._write_lock:
            with self._get_connection() as conn:
                conn.executemany(
                    """
                    INSERT INTO keyword_translations_cache (
                        src_kw_norm, context_key, chat_model, translated_en, updated_at
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(src_kw_norm, context_key, chat_model) DO UPDATE SET
                        translated_en=excluded.translated_en,
                        updated_at=excluded.updated_at
                    """,
                    rows,
                )
                conn.commit()

    def count_embeddings_for_notes(self, nids: Sequence[int], model_id: str) -> int:
        """Counts how many of the given nids have embeddings stored for model_id."""
        if not nids:
            return 0
        target_set = {int(n) for n in nids}

        if self.db_path != ":memory:":
            key_path = os.path.abspath(self.db_path)
            with _MATRIX_CACHE_GUARD:
                cached = _MATRIX_CACHE.get((key_path, model_id))
            if cached is not None:
                with self._get_connection() as conn:
                    row = conn.execute(
                        "SELECT COUNT(*), COALESCE(SUM(LENGTH(vector_blob)), 0), COALESCE(MAX(rowid), 0) "
                        "FROM note_embeddings WHERE model_id = ?",
                        (model_id,),
                    ).fetchone()
                    sig = (int(row[0]), int(row[1]), int(row[2]))
                    if sig == cached.signature:
                        idx_map = cached.nid_to_idx
                        return sum(1 for n in target_set if n in idx_map)

        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT nid FROM note_embeddings WHERE model_id = ?", (model_id,))
            return sum(1 for row in cur.fetchall() if row["nid"] in target_set)

    def get_indexed_models_stats(self) -> List[Dict[str, Any]]:
        """Returns statistics of all indexed models in note_embeddings."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT model_id, COUNT(nid) as note_count, SUM(LENGTH(vector_blob)) as bytes_used
                FROM note_embeddings
                GROUP BY model_id
                ORDER BY note_count DESC
                """
            )
            stats = []
            for row in cur.fetchall():
                b = row["bytes_used"] or 0
                stats.append(
                    {
                        "model_id": row["model_id"],
                        "note_count": row["note_count"],
                        "bytes_used": b,
                        "size_mb": round(b / (1024 * 1024), 2),
                    }
                )
            return stats

    def delete_embeddings_for_model(self, model_id: str) -> int:
        """Deletes all cached embeddings for a specific model."""
        with self._write_lock:
            with self._get_connection() as conn:
                cur = conn.cursor()
                cur.execute("DELETE FROM note_embeddings WHERE model_id = ?", (model_id,))
                conn.commit()
                deleted = cur.rowcount
        invalidate_embedding_cache(self.db_path, model_id)
        return deleted

    def delete_inactive_models(self, active_model_id: str) -> int:
        """Deletes all cached embeddings for models other than active_model_id."""
        with self._write_lock:
            with self._get_connection() as conn:
                cur = conn.cursor()
                cur.execute("DELETE FROM note_embeddings WHERE model_id != ?", (active_model_id,))
                conn.commit()
                deleted = cur.rowcount
        invalidate_embedding_cache(self.db_path)
        return deleted

    def merge_external_db(self, external_db_path: str) -> Dict[str, int]:
        """Merges notes_content and note_embeddings from an external ankihub_searcher.db file."""
        if not os.path.exists(external_db_path):
            raise FileNotFoundError(f"Database file not found: {external_db_path}")

        with self._write_lock:
            with self._get_connection() as conn:
                cur = conn.cursor()
                cur.execute("ATTACH DATABASE ? AS ext_db", (external_db_path,))
                try:
                    cur.execute(
                        """
                        INSERT OR IGNORE INTO notes_content (nid, mid, note_mod, content_hash, clean_text, clean_tags)
                        SELECT nid, mid, note_mod, content_hash, clean_text, clean_tags FROM ext_db.notes_content
                        """
                    )
                    notes_merged = cur.rowcount

                    cur.execute(
                        """
                        INSERT INTO note_embeddings (nid, model_id, content_hash, dim, vector_blob)
                        SELECT nid, model_id, content_hash, dim, vector_blob FROM ext_db.note_embeddings
                        WHERE true
                        ON CONFLICT(nid, model_id) DO UPDATE SET
                            content_hash=excluded.content_hash,
                            dim=excluded.dim,
                            vector_blob=excluded.vector_blob
                        """
                    )
                    embeddings_merged = cur.rowcount
                    conn.commit()
                finally:
                    cur.execute("DETACH DATABASE ext_db")

        invalidate_embedding_cache(self.db_path)
        invalidate_notes_mod_cache(self.db_path)
        return {"notes_merged": max(0, notes_merged), "embeddings_merged": max(0, embeddings_merged)}

    def export_db(self, target_path: str) -> float:
        """Exports a clean, self-contained SQLite backup (flushing WAL) to target_path.

        Returns the size of the exported file in MB.
        """
        abs_target = os.path.abspath(target_path)
        if abs_target == os.path.abspath(self.db_path):
            raise ValueError("Il file di destinazione non può coincidere con il database attivo.")

        os.makedirs(os.path.dirname(abs_target), exist_ok=True)
        if os.path.exists(abs_target):
            os.remove(abs_target)

        with self._get_connection() as src_conn:
            src_conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
            dest_conn = sqlite3.connect(abs_target)
            try:
                src_conn.backup(dest_conn)
            finally:
                dest_conn.close()

        return round(os.path.getsize(abs_target) / (1024 * 1024), 2)

    # ---------------- FTS5 Lexical Search ----------------

    def search_fts(
        self,
        keywords: Sequence[str],
        candidate_nids: Optional[Sequence[int]] = None,
        limit: int = 100,
    ) -> List[Tuple[int, float]]:
        """Searches notes_fts using BM25 ranking.

        keywords: list of terms/phrases.
        candidate_nids: optional collection of note IDs to filter within SQL.
        Returns list of (nid, normalized_bm25_score in [0, 1]).
        """
        if not keywords:
            return []

        if candidate_nids is not None and len(candidate_nids) == 0:
            return []

        # Sanitize query tokens:
        # 1. Discard bareword tokens < 3 characters and stopwords (English + Italian).
        # 2. Multi-word or hyphenated keywords -> phrase query ("il 1", "acute pancreatitis") in OR with significant individual tokens.
        # 3. Ensure no barewords contain hyphens (which FTS5 parses as operators) or characters other than [a-zA-Z0-9_].
        # 4. Escape internal double quotes in phrases.
        query_parts: List[str] = []
        seen_terms: Set[str] = set()

        for kw in keywords:
            if not kw or not kw.strip():
                continue

            # Split on whitespace, hyphens, and other punctuation
            all_words = re.findall(r"[A-Za-z0-9_]+", kw)
            if not all_words:
                continue

            # Multi-word or hyphenated phrase query in FTS5: preserves short alphanumeric parts like '1' inside the phrase
            if len(all_words) > 1:
                escaped_phrase = " ".join(all_words).replace('"', '""')
                phrase_clause = f'"{escaped_phrase}"'
                if phrase_clause not in seen_terms:
                    seen_terms.add(phrase_clause)
                    query_parts.append(phrase_clause)

            # Individual bareword tokens: strictly letters, digits, underscores, len >= 3, not in stopwords
            for w in all_words:
                if len(w) >= 3 and w.lower() not in _FTS_STOPWORDS and re.match(r"^[A-Za-z0-9_]+$", w):
                    stem = re.sub(r"(?:ies|es|s)$", "", w.lower())
                    token = f"{stem}*" if len(stem) >= 3 else f"{w.lower()}*"
                    if token not in seen_terms:
                        seen_terms.add(token)
                        query_parts.append(token)

        if not query_parts:
            return []

        fts_query = " OR ".join(query_parts)
        effective_limit = max(limit, 300)

        with self._get_connection() as conn:
            cur = conn.cursor()
            try:
                if candidate_nids is not None:
                    # Filter candidates directly inside SQL using a temp table to avoid SQLite variable limits (up to 30k+ NIDs)
                    conn.execute("CREATE TEMP TABLE temp_fts_cand (nid INTEGER PRIMARY KEY)")
                    conn.executemany("INSERT OR IGNORE INTO temp_fts_cand (nid) VALUES (?)", ((int(n),) for n in candidate_nids))
                    cur.execute(
                        """
                        SELECT f.nid, bm25(notes_fts, 1.0, 1.5) as score
                        FROM notes_fts f
                        JOIN temp_fts_cand c ON f.rowid = c.nid
                        WHERE notes_fts MATCH ?
                        ORDER BY score ASC
                        LIMIT ?
                        """,
                        (fts_query, effective_limit),
                    )
                    rows = cur.fetchall()
                    conn.execute("DROP TABLE IF EXISTS temp_fts_cand")
                else:
                    cur.execute(
                        """
                        SELECT nid, bm25(notes_fts, 1.0, 1.5) as score
                        FROM notes_fts
                        WHERE notes_fts MATCH ?
                        ORDER BY score ASC
                        LIMIT ?
                        """,
                        (fts_query, effective_limit),
                    )
                    rows = cur.fetchall()
            except sqlite3.OperationalError as e:
                # Fallback if syntax error occurs
                print(f"[SmartSearch] Notice: FTS5 query operational error: {e}")
                return []

        if not rows:
            return []

        filtered: List[Tuple[int, float]] = []
        for r in rows:
            nid = int(r["nid"])
            raw_bm = float(r["score"])
            # Invert to positive magnitude: higher is better
            abs_bm = max(0.0, -raw_bm)
            filtered.append((nid, abs_bm))

        if not filtered:
            return []

        # Normalize to [0, 1] using min-max relative to best score
        max_bm = max(s for _, s in filtered)
        if max_bm < 1e-6:
            return [(nid, 0.0) for nid, _ in filtered[:limit]]

        scored = [(nid, min(1.0, score / max_bm)) for nid, score in filtered]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    # ---------------- Run History & Safe Rollback Operations ----------------

    def save_run(self, record: RunRecord) -> None:
        """Saves a run record to run_history."""
        with self._write_lock:
            with self._get_connection() as conn:
                conn.execute(
                    """
                    INSERT INTO run_history (
                        run_id, created_at, deck_name, filtered_did, source_decks_json,
                        unit_title, unit_preview, total_matched_cids_json,
                        newly_unsuspended_cids_json, rolled_back, already_active_cids_json,
                        concept_coverage_json, unit_error, profile, search_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        deck_name=excluded.deck_name,
                        filtered_did=excluded.filtered_did,
                        rolled_back=excluded.rolled_back,
                        already_active_cids_json=excluded.already_active_cids_json,
                        concept_coverage_json=excluded.concept_coverage_json,
                        unit_error=excluded.unit_error,
                        profile=excluded.profile,
                        search_id=excluded.search_id
                    """,
                    (
                        record.run_id,
                        record.created_at,
                        record.deck_name,
                        record.filtered_did,
                        json.dumps(record.source_decks),
                        record.unit_title,
                        record.unit_preview,
                        json.dumps(record.total_matched_cids),
                        json.dumps(record.newly_unsuspended_cids),
                        record.rolled_back,
                        json.dumps(record.already_active_cids),
                        json.dumps(record.concept_coverage, ensure_ascii=False),
                        record.unit_error,
                        record.profile,
                        record.search_id,
                    ),
                )
                conn.commit()

    def get_runs(self, profile: Optional[str] = None, limit: Optional[int] = None) -> List[RunRecord]:
        """Retrieves past runs sorted by created_at DESC.

        If profile is provided, returns runs matching that profile PLUS legacy runs with profile = ''.
        """
        with self._get_connection() as conn:
            cur = conn.cursor()
            query = "SELECT * FROM run_history"
            params: List[Any] = []
            if profile is not None and profile != "":
                query += " WHERE profile = ? OR profile = ''"
                params.append(profile)
            query += " ORDER BY created_at DESC"
            if limit is not None and limit > 0:
                query += f" LIMIT {int(limit)}"
            cur.execute(query, params)
            records = []
            for row in cur.fetchall():
                row_keys = row.keys()
                active_json = row["already_active_cids_json"] if "already_active_cids_json" in row_keys else "[]"
                cov_json = row["concept_coverage_json"] if "concept_coverage_json" in row_keys else "[]"
                unit_err = row["unit_error"] if "unit_error" in row_keys else ""
                prof = row["profile"] if "profile" in row_keys else ""
                s_id = row["search_id"] if "search_id" in row_keys else ""
                records.append(
                    RunRecord(
                        run_id=row["run_id"],
                        created_at=row["created_at"],
                        deck_name=row["deck_name"],
                        filtered_did=row["filtered_did"],
                        source_decks=json.loads(row["source_decks_json"]),
                        unit_title=row["unit_title"],
                        unit_preview=row["unit_preview"],
                        total_matched_cids=json.loads(row["total_matched_cids_json"]),
                        newly_unsuspended_cids=json.loads(row["newly_unsuspended_cids_json"]),
                        rolled_back=row["rolled_back"],
                        already_active_cids=json.loads(active_json or "[]"),
                        concept_coverage=json.loads(cov_json or "[]"),
                        unit_error=unit_err or "",
                        profile=prof or "",
                        search_id=s_id or "",
                    )
                )
            return records

    def get_runs_by_search_id(self, search_id: str) -> List[RunRecord]:
        """Retrieves all run records belonging to a search batch by search_id."""
        if not search_id:
            return []
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM run_history WHERE search_id = ? ORDER BY created_at ASC", (search_id,))
            records = []
            for row in cur.fetchall():
                row_keys = row.keys()
                active_json = row["already_active_cids_json"] if "already_active_cids_json" in row_keys else "[]"
                cov_json = row["concept_coverage_json"] if "concept_coverage_json" in row_keys else "[]"
                unit_err = row["unit_error"] if "unit_error" in row_keys else ""
                prof = row["profile"] if "profile" in row_keys else ""
                s_id = row["search_id"] if "search_id" in row_keys else ""
                records.append(
                    RunRecord(
                        run_id=row["run_id"],
                        created_at=row["created_at"],
                        deck_name=row["deck_name"],
                        filtered_did=row["filtered_did"],
                        source_decks=json.loads(row["source_decks_json"]),
                        unit_title=row["unit_title"],
                        unit_preview=row["unit_preview"],
                        total_matched_cids=json.loads(row["total_matched_cids_json"]),
                        newly_unsuspended_cids=json.loads(row["newly_unsuspended_cids_json"]),
                        rolled_back=row["rolled_back"],
                        already_active_cids=json.loads(active_json or "[]"),
                        concept_coverage=json.loads(cov_json or "[]"),
                        unit_error=unit_err or "",
                        profile=prof or "",
                        search_id=s_id or "",
                    )
                )
            return records

    def get_latest_search_runs(self, profile: Optional[str] = None) -> List[RunRecord]:
        """Retrieves all run records from the most recent search batch."""
        all_runs = self.get_runs(profile=profile, limit=50)
        if not all_runs:
            return []
        latest_run = all_runs[0]
        if latest_run.search_id:
            return self.get_runs_by_search_id(latest_run.search_id)
        # Fallback for legacy runs without search_id: group runs created within 5 seconds
        target_time = latest_run.created_at
        return [r for r in all_runs if abs(r.created_at - target_time) <= 5]

    def get_run(self, run_id: str) -> Optional[RunRecord]:
        """Retrieves a single run record by run_id."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM run_history WHERE run_id = ?", (run_id,))
            row = cur.fetchone()
            if not row:
                return None
            row_keys = row.keys()
            active_json = row["already_active_cids_json"] if "already_active_cids_json" in row_keys else "[]"
            cov_json = row["concept_coverage_json"] if "concept_coverage_json" in row_keys else "[]"
            unit_err = row["unit_error"] if "unit_error" in row_keys else ""
            prof = row["profile"] if "profile" in row_keys else ""
            s_id = row["search_id"] if "search_id" in row_keys else ""
            return RunRecord(
                run_id=row["run_id"],
                created_at=row["created_at"],
                deck_name=row["deck_name"],
                filtered_did=row["filtered_did"],
                source_decks=json.loads(row["source_decks_json"]),
                unit_title=row["unit_title"],
                unit_preview=row["unit_preview"],
                total_matched_cids=json.loads(row["total_matched_cids_json"]),
                newly_unsuspended_cids=json.loads(row["newly_unsuspended_cids_json"]),
                rolled_back=row["rolled_back"],
                already_active_cids=json.loads(active_json or "[]"),
                concept_coverage=json.loads(cov_json or "[]"),
                unit_error=unit_err or "",
                profile=prof or "",
                search_id=s_id or "",
            )

    def is_filtered_deck_in_active_run(self, deck_name: str, filtered_did: Optional[int] = None) -> bool:
        """Checks if deck_name or filtered_did belongs to an active (non-rolled-back) run."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            if filtered_did:
                cur.execute(
                    "SELECT 1 FROM run_history WHERE rolled_back = 0 AND (deck_name = ? OR filtered_did = ?)",
                    (deck_name, filtered_did),
                )
            else:
                cur.execute(
                    "SELECT 1 FROM run_history WHERE rolled_back = 0 AND deck_name = ?",
                    (deck_name,),
                )
            return cur.fetchone() is not None

    def mark_run_rolled_back(self, run_id: str) -> None:
        """Marks a run as rolled back."""
        with self._write_lock:
            with self._get_connection() as conn:
                conn.execute("UPDATE run_history SET rolled_back = 1 WHERE run_id = ?", (run_id,))
                conn.commit()

    def delete_run(self, run_id: str) -> None:
        """Deletes a run record from history."""
        with self._write_lock:
            with self._get_connection() as conn:
                conn.execute("DELETE FROM run_history WHERE run_id = ?", (run_id,))
                conn.commit()

    def export_database(self, target_file_path: str) -> None:
        """Safely exports the entire SQLite database to a target file."""
        abs_target = os.path.abspath(target_file_path)
        if self.db_path != ":memory:" and abs_target == os.path.abspath(self.db_path):
            raise ValueError("Il file di destinazione non può coincidere con il database attivo.")
        os.makedirs(os.path.dirname(abs_target), exist_ok=True)
        if os.path.exists(abs_target):
            os.remove(abs_target)
        with self._get_connection() as src_conn:
            dst_conn = sqlite3.connect(abs_target)
            try:
                src_conn.backup(dst_conn)
            finally:
                dst_conn.close()

    def import_database(self, source_file_path: str) -> Dict[str, int]:
        """Imports and merges notes, embeddings, and keyword translations from an external database."""
        if not os.path.exists(source_file_path):
            raise FileNotFoundError(f"Source file not found: {source_file_path}")
        if self.db_path != ":memory:" and os.path.abspath(source_file_path) == os.path.abspath(self.db_path):
            raise ValueError("Il file sorgente non può coincidere con il database attivo.")

        with self._write_lock:
            with self._get_connection() as conn:
                conn.execute("ATTACH DATABASE ? AS src_db", (source_file_path,))
                try:
                    cur = conn.execute(
                        """
                        INSERT INTO notes_content (nid, mid, note_mod, content_hash, clean_text, clean_tags)
                        SELECT nid, mid, note_mod, content_hash, clean_text, clean_tags FROM src_db.notes_content
                        WHERE true
                        ON CONFLICT(nid) DO UPDATE SET
                            mid=excluded.mid,
                            note_mod=excluded.note_mod,
                            content_hash=excluded.content_hash,
                            clean_text=excluded.clean_text,
                            clean_tags=excluded.clean_tags
                        """
                    )
                    notes_imported = max(0, cur.rowcount)

                    conn.execute("DELETE FROM notes_fts WHERE rowid IN (SELECT nid FROM src_db.notes_content)")
                    conn.execute(
                        """
                        INSERT INTO notes_fts (rowid, nid, clean_text, clean_tags)
                        SELECT nid, nid, clean_text, clean_tags FROM src_db.notes_content
                        """
                    )

                    cur_emb = conn.execute(
                        """
                        INSERT INTO note_embeddings (nid, model_id, content_hash, dim, vector_blob)
                        SELECT nid, model_id, content_hash, dim, vector_blob FROM src_db.note_embeddings
                        WHERE true
                        ON CONFLICT(nid, model_id) DO UPDATE SET
                            content_hash=excluded.content_hash,
                            dim=excluded.dim,
                            vector_blob=excluded.vector_blob
                        """
                    )
                    embeddings_imported = max(0, cur_emb.rowcount)

                    has_kw_cache = (
                        conn.execute(
                            "SELECT 1 FROM src_db.sqlite_master "
                            "WHERE type = 'table' AND name = 'keyword_translations_cache'"
                        ).fetchone()
                        is not None
                    )
                    if has_kw_cache:
                        conn.execute(
                            """
                            INSERT INTO keyword_translations_cache (
                                src_kw_norm, context_key, chat_model, translated_en, updated_at
                            )
                            SELECT src_kw_norm, context_key, chat_model, translated_en, updated_at
                            FROM src_db.keyword_translations_cache
                            WHERE true
                            ON CONFLICT(src_kw_norm, context_key, chat_model) DO UPDATE SET
                                translated_en=excluded.translated_en,
                                updated_at=excluded.updated_at
                            WHERE excluded.updated_at >= keyword_translations_cache.updated_at
                            """
                        )

                    conn.commit()
                    res_dict = {"notes_imported": notes_imported, "embeddings_imported": embeddings_imported}
                except Exception:
                    conn.rollback()
                    raise
                finally:
                    conn.execute("DETACH DATABASE src_db")
        invalidate_embedding_cache(self.db_path)
        invalidate_notes_mod_cache(self.db_path)
        return res_dict
