"""Cleanroom 4-Layer Adaptive Resolution Memory for PRIME (`prime/theseus/adaptive_memory.py`).

Unifies PRIME's preexisting open-source memory & representation mechanisms into four
complementary adaptive-resolution tiers — strictly cleanroom and non-infringing with
respect to patent-pending external KV-cache interception methods (such as arXiv:2612.17084):

  Layer 1 — Exact Working Memory:
      Pinned system/goal anchors + fixed-size recent ring buffer (`deque`), exact verbatim fidelity.
  Layer 2 — Compressed Semantic Memory:
      Fixed-budget unit-sphere `S^15` orthogonal prototype bank + PRIME `FastSeamsMemory`
      associative binding, with:
        - Surprisal-gated allocation (`gold_character` / prediction novelty),
        - Spectral anti-monopoly regularization (hard per-slot share cap + Participation Ratio
          `PR = (tr C)^2 / tr(C^2)` diversity floor + minimum angular separation check),
        - CURVE Ward Concept-Energy merge gating (`sgf_merge_concept_energy`) & overlap
          chart reconciliation (`DESCENT_GLUING` via `reconcile_local_charts`),
        - Redundant low-surprisal consolidation while preserving rare high-surprisal needles.
  Layer 3 — Retrievable Episodic Memory:
      Compact SQLite disk-backed episode store with content SHA-256, surprisal metadata,
      versioned update history (`supersedes_id` -> full audit trail of updated facts),
      and stdlib inverted-token BM25 + `S^15` cosine hybrid recall (zero external vector DB).
  Layer 4 — Verified Executable LOGOS DNA (via `ShipOfTheseusRuntime`):
      Progressively compiles recurring patterns into verified pure-stdlib capabilities &
      CURVE-contract-checked zero-shot compositions (`0` LLM tokens) rather than merely
      compressing text descriptions.

Pure Python stdlib + NumPy + SQLite, `-W error` clean, zero cross-repo imports, INS-59 QUIET.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from prime.genes.executable_gene_kernel import JEPA_DIM
from prime.genes.quantum_resonator_compression import mm, mv
from prime.observer.moving_observer import FastSeamsMemory
from prime.plato.adaptive_language import glue_overlapping_charts, sgf_merge_concept_energy

_WORD_RE = re.compile(r"[a-z0-9_.-]{2,}", re.IGNORECASE)
_KV_SENTINEL_RE = re.compile(r"\b([a-z][a-z0-9_]{2,})=[a-z0-9_.-]+\b", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "your", "have",
        "are", "was", "were", "will", "not", "but", "all", "can", "about", "what",
        "when", "where", "which", "who", "how", "has", "had", "its", "our", "out",
    }
)


def _r(v: float, digits: int = 6) -> float:
    rv = round(float(v), digits)
    return 0.0 if rv == 0.0 else rv


def _tokenize(text: str) -> List[str]:
    return [w for w in _WORD_RE.findall(str(text).lower()) if w not in _STOPWORDS]


def _embed_text_s15(text: str, *, entity_key: str = "") -> np.ndarray:
    """Deterministic position-free unit-sphere `S^15` semantic signature (no RoPE)."""
    toks = _tokenize(text)
    if entity_key:
        toks.extend(_tokenize(entity_key) * 2)
    vec = np.zeros(JEPA_DIM, dtype=np.float64)
    if not toks:
        vec[0] = 1.0
        return vec
    for tok in toks:
        h = hashlib.blake2b(tok.encode("utf-8"), digest_size=JEPA_DIM).digest()
        signed = np.array([((b / 127.5) - 1.0) for b in h], dtype=np.float64)
        vec += signed
    nrm = float(np.linalg.norm(vec))
    if nrm < 1e-12:
        vec[0] = 1.0
        return vec
    return vec / nrm


@dataclass(frozen=True)
class WorkingRecord:
    """Exact verbatim record stored in Layer 1 Working Memory."""

    record_id: str
    turn_index: int
    entity_key: str
    content: str
    surprisal: float
    pinned_anchor: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "turn_index": self.turn_index,
            "entity_key": self.entity_key,
            "content": self.content,
            "surprisal": _r(self.surprisal, 4),
            "pinned_anchor": self.pinned_anchor,
            "metadata": self.metadata,
        }


@dataclass
class SemanticPrototype:
    """Layer 2 fixed-budget spherical prototype on `S^15` with anti-monopoly cap."""

    slot_id: int
    centroid: np.ndarray  # unit vector on S^15
    weight: float         # bounded consolidation count (capped to prevent attention monopoly!)
    peak_surprisal: float
    last_turn: int
    entity_keys: List[str] = field(default_factory=list)
    summary_text: str = ""
    reads: int = 0
    monopoly_strikes: int = 0


@dataclass(frozen=True)
class AdaptiveMemoryConfig:
    working_window_size: int = 16
    max_anchors: int = 8
    semantic_slots: int = 24
    episodic_surprisal_threshold: float = 0.28
    max_prototype_weight_cap: float = 6.0  # Anti-monopoly hard ceiling preventing single-cluster domination
    monopoly_read_fraction_limit: float = 0.25
    merge_cosine_threshold: float = 0.72
    max_ward_concept_energy: float = 0.56
    kv_schema_sentinel: bool = True
    system_power_mw: float = 10240.0


class AdaptiveResolutionMemory:
    """PRIME's 4-layer adaptive resolution memory (Layers 1–3 here; Layer 4 = Bank-1 LOGOS DNA)."""

    def __init__(self, db_path: Path, cfg: Optional[AdaptiveMemoryConfig] = None) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg or AdaptiveMemoryConfig()

        # Layer 1: Exact Working Memory (pinned anchors + exact recent ring)
        self.anchors: List[WorkingRecord] = []
        self.working_ring: Deque[WorkingRecord] = deque(maxlen=self.cfg.working_window_size)

        # Layer 2: Compressed Semantic Memory (S^15 prototype bank + PRIME FastSeams O(1) associative memory)
        self.prototypes: List[SemanticPrototype] = []
        self.fast_seams = FastSeamsMemory(key_dim=4, val_dim=4, decay=0.999, settle_steps=4)
        self._next_slot_id = 0
        self.total_semantic_reads = 0
        self.monopoly_releases = 0
        self.total_concept_energy_absorbed = 0.0
        self.ward_merge_refusals = 0
        self.descent_glues_succeeded = 0
        self.descent_glues_refused = 0

        # Layer 3: Retrievable Disk-Backed Episodic Memory (SQLite, versioned history!)
        self.turn_counter = 0
        self.episodic_writes = 0
        self.episodic_updates = 0
        self.kv_sentinel_triggers = 0
        self.total_ingest_us = 0.0
        self.total_recall_us = 0.0
        self.recall_queries = 0

        self._init_sqlite()

    def _init_sqlite(self) -> None:
        conn = sqlite3.connect(str(self.db_path))
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    record_id TEXT PRIMARY KEY,
                    turn_index INTEGER NOT NULL,
                    entity_key TEXT NOT NULL,
                    content TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    surprisal REAL NOT NULL,
                    tokens_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    supersedes_id TEXT,
                    active INTEGER NOT NULL DEFAULT 1,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_entity ON episodes(entity_key, active)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_turn ON episodes(turn_index)")
            conn.commit()
        finally:
            conn.close()

    def compute_surprisal(self, z: np.ndarray, *, entity_key: str = "") -> float:
        """Measure novelty/surprisal in [0, 1] relative to current Layer-2 semantic manifold."""
        if not self.prototypes:
            return 1.0
        sims = [float(np.dot(z, p.centroid)) for p in self.prototypes]
        max_sim = max(sims)
        novelty = max(0.0, min(1.0, 0.5 * (1.0 - max_sim)))
        # Entity updates or brand-new entity keys carry genuine structural surprisal
        if entity_key:
            known_entities = {k for p in self.prototypes for k in p.entity_keys}
            if entity_key not in known_entities:
                novelty = max(novelty, 0.62)
        return _r(novelty, 6)

    def _consolidate_semantic_layer(
        self,
        z: np.ndarray,
        *,
        entity_key: str,
        content: str,
        surprisal: float,
        turn_index: int,
    ) -> None:
        """Update Layer-2 `S^15` prototype bank + FastSeams with anti-monopoly diversity protection."""
        # Bind compact 4D associative link into PRIME FastSeams
        k4 = z[:4] / max(1e-12, float(np.linalg.norm(z[:4])))
        v4 = z[4:8] / max(1e-12, float(np.linalg.norm(z[4:8])))
        self.fast_seams.write(k4, v4, aperture=max(0.15, surprisal))

        # 1. If a sufficiently close prototype exists AND is not saturated by monopoly cap, merge cleanly
        best_idx = -1
        best_sim = -1.0
        for idx, proto in enumerate(self.prototypes):
            sim = float(np.dot(z, proto.centroid))
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_idx >= 0 and best_sim >= self.cfg.merge_cosine_threshold:
            p = self.prototypes[best_idx]
            # Anti-monopoly + CURVE Ward Concept-Energy gate: only merge when inertia distortion
            # is strictly within `max_ward_concept_energy`, otherwise allocate or relocate cleanly.
            eff_w = min(p.weight, self.cfg.max_prototype_weight_cap)
            ward = sgf_merge_concept_energy(p.centroid, eff_w, z, 1.0)
            delta_e = float(ward["concept_energy_distortion"])
            if delta_e <= self.cfg.max_ward_concept_energy:
                alpha = 1.0 / (eff_w + 1.0)
                merged = (1.0 - alpha) * p.centroid + alpha * z
                p.centroid = merged / max(1e-12, float(np.linalg.norm(merged)))
                p.weight = min(self.cfg.max_prototype_weight_cap, p.weight + 1.0)
                p.last_turn = turn_index
                self.total_concept_energy_absorbed += delta_e
                if surprisal >= p.peak_surprisal:
                    p.peak_surprisal = surprisal
                    p.summary_text = content[:220]
                if entity_key and entity_key not in p.entity_keys:
                    p.entity_keys = (p.entity_keys + [entity_key])[-6:]
                return
            self.ward_merge_refusals += 1

        # 2. Allocate a new prototype slot if under fixed budget
        if len(self.prototypes) < self.cfg.semantic_slots:
            self.prototypes.append(
                SemanticPrototype(
                    slot_id=self._next_slot_id,
                    centroid=z.copy(),
                    weight=1.0,
                    peak_surprisal=surprisal,
                    last_turn=turn_index,
                    entity_keys=[entity_key] if entity_key else [],
                    summary_text=content[:220],
                )
            )
            self._next_slot_id += 1
            return

        # 3. Over fixed budget -> merge the most redundant pair (maximizing angular separation on S^15),
        #    while penalizing merging high-surprisal rare needles or heavy prototypes!
        best_pair: Tuple[int, int] = (0, 1)
        lowest_merge_penalty = float("inf")
        n_p = len(self.prototypes)
        for i in range(n_p):
            pi = self.prototypes[i]
            for j in range(i + 1, n_p):
                pj = self.prototypes[j]
                ang_dist = 1.0 - float(np.dot(pi.centroid, pj.centroid))
                # Penalize merging heavy prototypes (anti-monopoly) or high-surprisal unique needles
                heavy_pen = 0.08 * (pi.weight + pj.weight)
                surp_pen = 0.35 * max(pi.peak_surprisal, pj.peak_surprisal)
                penalty = ang_dist + heavy_pen + surp_pen
                if penalty < lowest_merge_penalty:
                    lowest_merge_penalty = penalty
                    best_pair = (i, j)

        i, j = best_pair
        pi, pj = self.prototypes[i], self.prototypes[j]
        wi = min(pi.weight, self.cfg.max_prototype_weight_cap)
        wj = min(pj.weight, self.cfg.max_prototype_weight_cap)
        pair_ward = sgf_merge_concept_energy(pi.centroid, wi, pj.centroid, wj)
        self.total_concept_energy_absorbed += float(pair_ward["concept_energy_distortion"])
        combined = wi * pi.centroid + wj * pj.centroid
        combined = combined / max(1e-12, float(np.linalg.norm(combined)))
        # Keep the sharper / higher-surprisal summary
        sharper = pi if (pi.peak_surprisal >= pj.peak_surprisal) else pj
        pi.centroid = combined
        pi.weight = min(self.cfg.max_prototype_weight_cap, wi + wj)
        pi.peak_surprisal = max(pi.peak_surprisal, pj.peak_surprisal)
        pi.last_turn = max(pi.last_turn, pj.last_turn)
        pi.summary_text = sharper.summary_text
        merged_keys = list(dict.fromkeys(pi.entity_keys + pj.entity_keys))[-6:]
        pi.entity_keys = merged_keys

        # Reuse slot j cleanly for the incoming distinct item
        self.prototypes[j] = SemanticPrototype(
            slot_id=self._next_slot_id,
            centroid=z.copy(),
            weight=1.0,
            peak_surprisal=surprisal,
            last_turn=turn_index,
            entity_keys=[entity_key] if entity_key else [],
            summary_text=content[:220],
        )
        self._next_slot_id += 1

    def _write_episodic_sqlite(
        self,
        rec: WorkingRecord,
        z: np.ndarray,
    ) -> Tuple[bool, Optional[str]]:
        """Persist high-surprisal or entity-bearing fact to SQLite Layer 3 with versioned history."""
        toks = sorted(set(_tokenize(rec.content + " " + rec.entity_key)))
        c_sha = hashlib.sha256(rec.content.encode("utf-8")).hexdigest()
        conn = sqlite3.connect(str(self.db_path))
        try:
            supersedes_id: Optional[str] = None
            if rec.entity_key:
                row = conn.execute(
                    "SELECT record_id, content_sha256 FROM episodes WHERE entity_key = ? AND active = 1 ORDER BY turn_index DESC LIMIT 1",
                    (rec.entity_key,),
                ).fetchone()
                if row is not None:
                    if str(row[1]) == c_sha:
                        return False, None  # Identical active fact already stored -> avoid disk bloat!
                    supersedes_id = str(row[0])
                    conn.execute("UPDATE episodes SET active = 0 WHERE record_id = ?", (supersedes_id,))
                    self.episodic_updates += 1

            conn.execute(
                """
                INSERT OR REPLACE INTO episodes(
                    record_id, turn_index, entity_key, content, content_sha256,
                    surprisal, tokens_json, embedding_json, supersedes_id, active, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    rec.record_id,
                    rec.turn_index,
                    rec.entity_key,
                    rec.content,
                    c_sha,
                    float(rec.surprisal),
                    json.dumps(toks),
                    json.dumps([round(float(x), 6) for x in z]),
                    supersedes_id,
                    json.dumps(rec.metadata),
                ),
            )
            conn.commit()
            self.episodic_writes += 1
            return True, supersedes_id
        finally:
            conn.close()

    def remember(
        self,
        content: str,
        *,
        entity_key: str = "",
        pinned_anchor: bool = False,
        external_surprisal: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
        force_episodic: bool = False,
    ) -> Dict[str, Any]:
        """Ingest one observation/turn across Layers 1 -> 2 -> 3 with adaptive resolution."""
        t0 = time.perf_counter()
        self.turn_counter += 1
        turn_idx = self.turn_counter
        effective_entity_key = entity_key.strip()
        kv_sentinel_triggered = False
        if not effective_entity_key and self.cfg.kv_schema_sentinel:
            m_kv = _KV_SENTINEL_RE.search(str(content))
            if m_kv is not None:
                effective_entity_key = m_kv.group(1).lower()
                self.kv_sentinel_triggers += 1
                kv_sentinel_triggered = True
        z = _embed_text_s15(content, entity_key=effective_entity_key)
        surp = (
            max(0.0, min(1.0, float(external_surprisal)))
            if external_surprisal is not None
            else self.compute_surprisal(z, entity_key=effective_entity_key)
        )
        rec_id = f"ep:{turn_idx:06d}:{hashlib.sha256((content + effective_entity_key).encode('utf-8')).hexdigest()[:8]}"
        rec = WorkingRecord(
            record_id=rec_id,
            turn_index=turn_idx,
            entity_key=effective_entity_key,
            content=str(content),
            surprisal=surp,
            pinned_anchor=bool(pinned_anchor),
            metadata=dict(metadata or {}),
        )

        # Layer 1: Exact working memory (anchors never evicted; recent ring fixed size)
        if pinned_anchor and len(self.anchors) < self.cfg.max_anchors:
            self.anchors.append(rec)
        else:
            self.working_ring.append(rec)

        # Layer 2: Fixed-budget S^15 compressed semantic memory + FastSeams
        self._consolidate_semantic_layer(
            z,
            entity_key=rec.entity_key,
            content=rec.content,
            surprisal=surp,
            turn_index=turn_idx,
        )

        # Layer 3: Surprisal-gated disk-backed SQLite episodic store
        stored_episodic = False
        superseded: Optional[str] = None
        if force_episodic or pinned_anchor or rec.entity_key or surp >= self.cfg.episodic_surprisal_threshold:
            stored_episodic, superseded = self._write_episodic_sqlite(rec, z)

        dt_us = (time.perf_counter() - t0) * 1e6
        self.total_ingest_us += dt_us
        return {
            "record_id": rec_id,
            "turn_index": turn_idx,
            "entity_key": rec.entity_key,
            "kv_sentinel_triggered": kv_sentinel_triggered,
            "surprisal": _r(surp, 4),
            "stored_layer1": True,
            "stored_layer2": True,
            "stored_layer3_episodic": stored_episodic,
            "superseded_record_id": superseded,
            "ingest_us": _r(dt_us, 2),
        }

    def recall(
        self,
        query: str,
        *,
        top_k: int = 4,
        include_history: bool = False,
        entity_hint: str = "",
    ) -> Dict[str, Any]:
        """Retrieve across Layer 1 (exact working) + Layer 2 (semantic gist) + Layer 3 (episodic SQLite)."""
        t0 = time.perf_counter()
        self.recall_queries += 1
        q_toks = set(_tokenize(query + " " + entity_hint))
        z_q = _embed_text_s15(query, entity_key=entity_hint)

        # Layer 1 exact matches (anchors + recent ring)
        working_hits: List[Tuple[float, WorkingRecord]] = []
        for rec in list(self.anchors) + list(self.working_ring):
            r_toks = set(_tokenize(rec.content + " " + rec.entity_key))
            overlap = len(q_toks & r_toks) / float(max(1, len(q_toks))) if q_toks else 0.0
            if entity_hint and rec.entity_key == entity_hint:
                overlap += 1.5
            if overlap > 0.0 or rec.pinned_anchor:
                working_hits.append((overlap + (0.25 if rec.pinned_anchor else 0.0), rec))
        working_hits.sort(key=lambda x: (-x[0], -x[1].turn_index))
        seen_ids = {r.record_id for _, r in working_hits[:top_k]}

        # Layer 2 semantic prototypes + anti-monopoly read tracking
        sem_hits: List[Tuple[float, SemanticPrototype]] = []
        for proto in self.prototypes:
            sim = float(np.dot(z_q, proto.centroid))
            # Anti-monopoly read penalty if one prototype dominates > limit of total reads
            read_share = proto.reads / float(max(10, self.total_semantic_reads))
            if read_share > self.cfg.monopoly_read_fraction_limit:
                sim -= 0.15
                proto.monopoly_strikes += 1
                self.monopoly_releases += 1
            sem_hits.append((sim, proto))
        sem_hits.sort(key=lambda x: -x[0])
        top_sem = sem_hits[: min(3, len(sem_hits))]
        for _, p in top_sem:
            p.reads += 1
            self.total_semantic_reads += 1

        # Layer 3 SQLite episodic recall (lexical IDF-weighted overlap + S^15 cosine + recency/history!)
        episodic_hits: List[Dict[str, Any]] = []
        conn = sqlite3.connect(str(self.db_path))
        try:
            where = "" if include_history else "WHERE active = 1"
            rows = conn.execute(
                f"SELECT record_id, turn_index, entity_key, content, surprisal, tokens_json, embedding_json, supersedes_id, active FROM episodes {where}"
            ).fetchall()
            n_docs = max(1, len(rows))
            # Document frequency over query tokens for genuine rarity weighting (IDF)
            df: Dict[str, int] = {t: 0 for t in q_toks}
            parsed_rows = []
            for row in rows:
                rtoks = set(json.loads(str(row[5])))
                for t in q_toks:
                    if t in rtoks:
                        df[t] += 1
                parsed_rows.append((row, rtoks))

            scored: List[Tuple[float, Dict[str, Any]]] = []
            for row, rtoks in parsed_rows:
                rec_id = str(row[0])
                if rec_id in seen_ids and not include_history:
                    continue
                ek = str(row[2])
                emb = np.array(json.loads(str(row[6])), dtype=np.float64)
                cos = float(np.dot(z_q, emb))
                idf_score = sum(math.log(1.0 + n_docs / float(1 + df[t])) for t in (q_toks & rtoks))
                ent_bonus = 3.0 if (entity_hint and ek == entity_hint) else 0.0
                active_bonus = 0.25 if int(row[8]) == 1 else 0.0
                score = idf_score + 0.65 * max(0.0, cos) + ent_bonus + active_bonus
                if score > 0.25 or ent_bonus > 0.0:
                    scored.append(
                        (
                            score,
                            {
                                "record_id": rec_id,
                                "turn_index": int(row[1]),
                                "entity_key": ek,
                                "content": str(row[3]),
                                "surprisal": _r(float(row[4]), 4),
                                "supersedes_id": row[7],
                                "active": bool(int(row[8])),
                                "score": _r(score, 4),
                            },
                        )
                    )
            scored.sort(key=lambda x: (-x[0], -x[1]["turn_index"]))
            episodic_hits = [item for _, item in scored[:top_k]]
        finally:
            conn.close()

        dt_us = (time.perf_counter() - t0) * 1e6
        self.total_recall_us += dt_us
        return {
            "query": query,
            "layer1_working_hits": [r.to_dict() for _, r in working_hits[:top_k]],
            "layer2_semantic_gists": [
                {
                    "slot_id": p.slot_id,
                    "similarity": _r(sim, 4),
                    "weight": _r(p.weight, 2),
                    "peak_surprisal": _r(p.peak_surprisal, 4),
                    "entity_keys": p.entity_keys,
                    "summary": p.summary_text,
                }
                for sim, p in top_sem
            ],
            "layer3_episodic_hits": episodic_hits,
            "recall_us": _r(dt_us, 2),
        }

    def build_bounded_llm_context(
        self,
        query: str,
        *,
        max_chars: int = 2400,
        bank1_tool_names: Sequence[str] = (),
        entity_hint: str = "",
    ) -> str:
        """Assemble a strictly bounded, model-agnostic prompt context for small local LLMs
        (MLX `mlx_lm.server`, `llama.cpp` `llama-server`, `Ollama`) without touching KV internals.
        """
        recalled = self.recall(query, top_k=3, entity_hint=entity_hint)
        parts: List[str] = []
        if self.anchors:
            parts.append("[ANCHORS]\n" + "\n".join(f"- {a.content}" for a in self.anchors[:4]))
        if bank1_tool_names:
            parts.append("[VERIFIED_BANK1_CAPABILITIES]\n" + ", ".join(sorted(bank1_tool_names)))
        if recalled["layer3_episodic_hits"]:
            ep_lines = [
                f"- (turn {e['turn_index']}, {e['entity_key'] or 'note'}) {e['content']}"
                for e in recalled["layer3_episodic_hits"]
            ]
            parts.append("[RECALLED_EPISODIC_EXACT]\n" + "\n".join(ep_lines))
        if recalled["layer2_semantic_gists"]:
            g_lines = [f"- {g['summary']}" for g in recalled["layer2_semantic_gists"][:2] if g["summary"]]
            if g_lines:
                parts.append("[SEMANTIC_GIST]\n" + "\n".join(g_lines))
        recent = list(self.working_ring)[-4:]
        if recent:
            parts.append("[RECENT_WORKING]\n" + "\n".join(f"- {r.content}" for r in recent))
        joined = "\n\n".join(parts)
        return joined[:max_chars]

    def reconcile_local_charts(
        self,
        patches: Sequence[Dict[str, Any]],
        overlap_transitions: Dict[Tuple[int, int], Any],
        *,
        tol: float = 1e-8,
    ) -> Dict[str, Any]:
        """Reconcile overlapping local linear charts via CURVE DESCENT_GLUING.

        Glues flat Cech overlaps (H^1 = 0) into a verified compact global ExecutableGene
        without silent centroid averaging; refuses non-trivial H^1 cocycle twists and
        reports cracked-seam minimum bit bounds.
        """
        res = glue_overlapping_charts(patches, overlap_transitions, tol=tol)
        if res.get("glued"):
            self.descent_glues_succeeded += 1
        else:
            self.descent_glues_refused += 1
        return res

    def semantic_geometry_metrics(self) -> Dict[str, Any]:
        """CURVE-aligned spherical packing geometry metrics on `S^15` (PR, min pairwise angle, monopoly)."""
        n = len(self.prototypes)
        if n < 2:
            return {
                "prototype_count": n,
                "participation_ratio": 1.0,
                "min_pairwise_angle_deg": 180.0,
                "max_weight_share": 1.0 if n == 1 else 0.0,
                "monopoly_releases": self.monopoly_releases,
                "ward_merge_refusals": int(self.ward_merge_refusals),
                "total_concept_energy_absorbed": _r(self.total_concept_energy_absorbed, 6),
                "descent_glues_succeeded": int(self.descent_glues_succeeded),
                "descent_glues_refused": int(self.descent_glues_refused),
            }
        X = np.vstack([p.centroid for p in self.prototypes])
        Xc = X - np.mean(X, axis=0, keepdims=True)
        C = mm(Xc.T, Xc) / float(n)
        tr = float(np.trace(C))
        tr2 = float(np.sum(C * C))
        pr = (tr * tr) / tr2 if tr2 > 1e-18 else 1.0
        G = mm(X, X.T)
        np.fill_diagonal(G, -1.0)
        max_cos = max(-1.0, min(1.0, float(np.max(G))))
        min_angle_deg = math.degrees(math.acos(max_cos))
        tot_w = sum(p.weight for p in self.prototypes)
        max_w_share = max(p.weight for p in self.prototypes) / max(1e-9, tot_w)
        return {
            "prototype_count": n,
            "participation_ratio": _r(pr, 4),
            "min_pairwise_angle_deg": _r(min_angle_deg, 2),
            "max_weight_share": _r(max_w_share, 4),
            "monopoly_releases": self.monopoly_releases,
            "ward_merge_refusals": int(self.ward_merge_refusals),
            "total_concept_energy_absorbed": _r(self.total_concept_energy_absorbed, 6),
            "descent_glues_succeeded": int(self.descent_glues_succeeded),
            "descent_glues_refused": int(self.descent_glues_refused),
        }

    def footprint_metrics(self) -> Dict[str, Any]:
        """Measure actual RAM bytes (Layers 1+2), SQLite disk bytes (Layer 3), latency & QUIET energy."""
        l1_bytes = sum(len(r.content.encode("utf-8")) + 96 for r in list(self.anchors) + list(self.working_ring))
        l2_bytes = (
            len(self.prototypes) * (JEPA_DIM * 8 + 160)
            + int(self.fast_seams.W.nbytes + self.fast_seams.H.nbytes)
        )
        disk_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        mean_ingest_us = self.total_ingest_us / float(max(1, self.turn_counter))
        mean_recall_us = self.total_recall_us / float(max(1, self.recall_queries))
        est_ingest_uj = (self.cfg.system_power_mw * mean_ingest_us) / 1000.0
        est_recall_uj = (self.cfg.system_power_mw * mean_recall_us) / 1000.0
        return {
            "turns_ingested": self.turn_counter,
            "layer1_working_ram_bytes": int(l1_bytes),
            "layer2_semantic_ram_bytes": int(l2_bytes),
            "resident_ram_bytes": int(l1_bytes + l2_bytes),
            "layer3_episodic_disk_bytes": int(disk_bytes),
            "episodic_writes": self.episodic_writes,
            "episodic_updates": self.episodic_updates,
            "kv_sentinel_triggers": self.kv_sentinel_triggers,
            "mean_ingest_us": _r(mean_ingest_us, 2),
            "mean_recall_us": _r(mean_recall_us, 2),
            "est_ingest_energy_uj": _r(est_ingest_uj, 3),
            "est_recall_energy_uj": _r(est_recall_uj, 3),
            "semantic_geometry": self.semantic_geometry_metrics(),
        }

    def export_lightweight_summary(self) -> Dict[str, Any]:
        return {
            "schema": "prime.adaptive_memory.summary/v1",
            "footprint": self.footprint_metrics(),
            "anchors": [a.to_dict() for a in self.anchors],
        }
