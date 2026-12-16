"""PROJECT VIVA 2.0 — Real Neural Plato's Key Core + MLX Qwen3 Streaming (`neural_plato_core.py`).

Unifies:
  1. `(A)` External cached open-weight streaming LLM via Apple MLX
     (`mlx-community/Qwen3-4B-Instruct-2507-4bit`, optional low-RAM `Qwen3-1.7B-4bit`).
  2. `(C)` Real Neural Plato's Key Subspace & Online Fast-Weight Memory:
     - Probes genuine model penultimate hidden states h_t in R^d directly on M5;
     - Expands an incremental orthonormal Plato chart U_k in R^{d x k} (k <= 16)
       whenever incoming conversation hidden states carry unresolved residual energy
       outside span(U_k);
     - Updates an online gated Delta-rule fast-weight associative operator
       M_fast in R^{k x k} with spectral-norm ceiling ||M_fast||_2 <= r_max and
       reversible Checkpoint / Rollback (no external regex/SQLite RAG wrapper!).
  3. Non-blocking Skydive tool-dispatch parser: strips `[SKYDIVE:{...}]` tags from
     spoken voice while handing structured async tasks straight to `SkydiveAsyncExecutor`.

Zero cross-repo imports, Python 3.9+ safe, `-W error` safe, works headless with a clean
lightweight backend when `mlx_lm` is omitted in unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
import re
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Protocol, Tuple

import numpy as np

from prime.anthropos.geometry_lab import _fmm, _fmv


DEFAULT_PRIMARY_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
DEFAULT_FAST_MODEL = "mlx-community/Qwen3-1.7B-4bit"

_SKYDIVE_TAG_RE = re.compile(r"\[SKYDIVE:(\{.*?\})\]")
_EMOJI_CLEAN_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U00002600-\U000026FF"
    "]+",
    flags=re.UNICODE,
)


def sanitize_for_speech(text: str) -> str:
    """Clean markdown, emojis, and internal `<think>` blocks so TTS sounds purely human."""
    cleaned = re.sub(r"<think>.*?</think>", " ", str(text or ""), flags=re.DOTALL)
    cleaned = _SKYDIVE_TAG_RE.sub("", cleaned)
    cleaned = _EMOJI_CLEAN_RE.sub("", cleaned)
    cleaned = cleaned.replace("`", "").replace("**", "").replace("*", "").replace("#", "")
    return " ".join(cleaned.split()).strip()


def extract_skydive_calls(text: str) -> List[Dict[str, Any]]:
    """Extract structured `[SKYDIVE:{...}]` async tool calls emitted by the model."""
    calls: List[Dict[str, Any]] = []
    for match in _SKYDIVE_TAG_RE.finditer(str(text or "")):
        raw_json = match.group(1)
        try:
            obj = json.loads(raw_json)
            if isinstance(obj, dict) and obj.get("tool"):
                calls.append(obj)
        except Exception:
            continue
    return calls


class NeuralTextBackend(Protocol):
    model_id: str
    hidden_dim: int

    def probe_hidden_vector(self, text: str) -> np.ndarray:
        ...

    def stream_chat_tokens(
        self,
        messages: List[Dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[str]:
        ...


class DeterministicHeadlessBackend:
    """Lightweight CPU backend used ONLY in headless CI/unit tests without MLX weights."""

    def __init__(self, hidden_dim: int = 128) -> None:
        self.model_id = "headless-deterministic-test-backend"
        self.hidden_dim = int(hidden_dim)

    def probe_hidden_vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.hidden_dim, dtype=np.float64)
        tokens = re.findall(r"[a-z0-9_]+", str(text or "").lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=32).digest()
            for i in range(self.hidden_dim):
                b = digest[i % 32]
                phase = 0.37 * float(i + 1) + 0.19 * float(b)
                vec[i] += math.cos(phase) * ((float(b) / 127.5) - 1.0)
        nrm = float(np.linalg.norm(vec))
        if nrm < 1e-12:
            vec[0] = 1.0
            return vec
        return vec / nrm

    def stream_chat_tokens(
        self,
        messages: List[Dict[str, str]],
        *,
        max_tokens: int = 180,
        temperature: float = 0.65,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[str]:
        user_msg = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_msg = str(m.get("content", "")).strip()
                break
        lower = user_msg.lower()
        if any(k in lower for k in ("read", "spec", "doc", "file", "research", "check")):
            reply = (
                "I'm pulling that up for you right now while we keep talking. "
                "Give me just a second to inspect the file.\n"
                "[SKYDIVE:{\"tool\":\"search_workspace\",\"arg\":\"PROJECT_VIVA_SPEC\"}]"
            )
        else:
            reply = "I hear you clearly. Everything is running smoothly here, and we can explore whatever you'd like next."
        for word in reply.split(" "):
            if cancel_event is not None and cancel_event.is_set():
                return
            yield word + " "


class MlxQwenNeuralBackend:
    """Real Apple Silicon MLX backend running cached Qwen3-4B / 1.7B locally."""

    def __init__(self, model_id: str = DEFAULT_PRIMARY_MODEL) -> None:
        self.model_id = str(model_id)
        self.hidden_dim = 2560
        self._model: Any = None
        self._tokenizer: Any = None
        self._lock = threading.Lock()
        self.load_seconds = 0.0

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            t0 = time.perf_counter()
            from mlx_lm import load  # type: ignore

            model, tokenizer = load(self.model_id)
            self._model = model
            self._tokenizer = tokenizer
            # Discover true hidden dimension dynamically from loaded weights
            try:
                inner = getattr(model, "model", model)
                if hasattr(inner, "embed_tokens") and hasattr(inner.embed_tokens, "weight"):
                    self.hidden_dim = int(inner.embed_tokens.weight.shape[-1])
            except Exception:
                pass
            self.load_seconds = round(time.perf_counter() - t0, 3)

    def probe_hidden_vector(self, text: str) -> np.ndarray:
        """Extract L2-normalized mean penultimate hidden state h_t from Qwen3 on M5."""
        self.ensure_loaded()
        import mlx.core as mx  # type: ignore

        clean = " ".join(str(text or "").strip().split())[:600]
        if not clean:
            out = np.zeros(self.hidden_dim, dtype=np.float64)
            out[0] = 1.0
            return out
        with self._lock:
            toks = self._tokenizer.encode(clean)
            if not toks:
                out = np.zeros(self.hidden_dim, dtype=np.float64)
                out[0] = 1.0
                return out
            ids = mx.array([toks[-128:]])
            inner = getattr(self._model, "model", None)
            if inner is None:
                out = np.zeros(self.hidden_dim, dtype=np.float64)
                out[0] = 1.0
                return out
            h = inner(ids)
            pooled = mx.mean(h[0], axis=0)
            mx.eval(pooled)
            arr = np.asarray(pooled.tolist(), dtype=np.float64)
        self.hidden_dim = int(arr.size)
        nrm = float(np.linalg.norm(arr))
        if nrm < 1e-12:
            arr = np.zeros_like(arr)
            arr[0] = 1.0
            return arr
        return arr / nrm

    def stream_chat_tokens(
        self,
        messages: List[Dict[str, str]],
        *,
        max_tokens: int = 220,
        temperature: float = 0.65,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[str]:
        self.ensure_loaded()
        from mlx_lm import stream_generate  # type: ignore
        from mlx_lm.sample_utils import make_sampler  # type: ignore

        prompt = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        sampler = make_sampler(temp=float(temperature))
        with self._lock:
            for resp in stream_generate(
                self._model,
                self._tokenizer,
                prompt=prompt,
                max_tokens=int(max_tokens),
                sampler=sampler,
            ):
                if cancel_event is not None and cancel_event.is_set():
                    break
                if resp.text:
                    yield str(resp.text)


@dataclass
class PlatoEpisode:
    turn_id: int
    user_text: str
    assistant_text: str
    plato_coord: np.ndarray
    novelty: float


@dataclass
class PlatoFastWeightCheckpoint:
    basis_cols: int
    basis_matrix: np.ndarray
    m_fast: np.ndarray
    episode_count: int


class PlatoSpectralFastWeightMemory:
    """Online Plato's Key spectral chart U_k + Delta-rule fast-weight M_fast in real R^d."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        max_rank: int = 16,
        novelty_split_threshold: float = 0.35,
        decay: float = 0.96,
        eta: float = 0.25,
        spectral_cap: float = 2.5,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.max_rank = int(max_rank)
        self.novelty_split_threshold = float(novelty_split_threshold)
        self.decay = float(decay)
        self.eta = float(eta)
        self.spectral_cap = float(spectral_cap)

        # Orthonormal basis rows: shape (rank, hidden_dim)
        self.basis: List[np.ndarray] = []
        self.m_fast = np.zeros((self.max_rank, self.max_rank), dtype=np.float64)
        self.episodes: List[PlatoEpisode] = []
        self.checkpoints: List[PlatoFastWeightCheckpoint] = []
        self.total_subspace_expansions = 0
        self.last_novelty = 0.0

    def _reset_dim_if_changed(self, d: int) -> None:
        if d != self.hidden_dim:
            self.hidden_dim = int(d)
            self.basis = []
            self.m_fast.fill(0.0)
            self.episodes = []
            self.checkpoints = []

    def project(self, h: np.ndarray) -> Tuple[np.ndarray, float]:
        """Project h in R^d onto current Plato chart U_k; return (k_vec, orthogonal_residual_norm)."""
        h_arr = np.asarray(h, dtype=np.float64).reshape(-1)
        self._reset_dim_if_changed(h_arr.size)
        if not self.basis:
            return np.zeros(self.max_rank, dtype=np.float64), 1.0
        U = np.vstack(self.basis)  # (r, d)
        coeffs = _fmv(U, h_arr)
        recon = np.einsum("rk,r->k", U, coeffs)
        resid = h_arr - recon
        resid_norm = float(np.linalg.norm(resid))
        padded = np.zeros(self.max_rank, dtype=np.float64)
        padded[: coeffs.size] = coeffs
        return padded, resid_norm

    def observe_and_adapt(
        self,
        h_user: np.ndarray,
        h_reply: Optional[np.ndarray],
        *,
        turn_id: int,
        user_text: str,
        assistant_text: str,
    ) -> Dict[str, Any]:
        """Expand Plato chart if residual novelty is high, and update Delta-rule fast weights."""
        h_u = np.asarray(h_user, dtype=np.float64).reshape(-1)
        self._reset_dim_if_changed(h_u.size)

        k_vec, resid_norm = self.project(h_u)
        self.last_novelty = resid_norm

        # Differentiate subspace chart when residual orthogonality exceeds threshold
        expanded = False
        if len(self.basis) < self.max_rank and resid_norm >= self.novelty_split_threshold:
            U_cur = np.vstack(self.basis) if self.basis else None
            resid_vec = h_u if U_cur is None else (h_u - np.einsum("rk,r->k", U_cur, _fmv(U_cur, h_u)))
            rn = float(np.linalg.norm(resid_vec))
            if rn > 1e-8:
                self.basis.append(resid_vec / rn)
                self.total_subspace_expansions += 1
                expanded = True
                k_vec, _ = self.project(h_u)

        # Delta-rule fast-weight associative update k_vec -> v_vec (dialogue reply state)
        h_v = h_u if h_reply is None else np.asarray(h_reply, dtype=np.float64).reshape(-1)
        v_vec, _ = self.project(h_v)
        pred_v = _fmv(self.m_fast, k_vec)
        delta_v = v_vec - pred_v
        self.m_fast = self.decay * self.m_fast + self.eta * np.outer(delta_v, k_vec)

        # Enforce spectral-norm ceiling to preserve bounded stability
        s_vals = np.linalg.svd(self.m_fast, compute_uv=False)
        top_sv = float(s_vals[0]) if s_vals.size else 0.0
        if top_sv > self.spectral_cap:
            self.m_fast = self.m_fast * (self.spectral_cap / top_sv)
            top_sv = self.spectral_cap

        # Store compact k-dim Plato episode coordinate (no giant dense vectors!)
        self.episodes.append(
            PlatoEpisode(
                turn_id=turn_id,
                user_text=user_text[:280],
                assistant_text=assistant_text[:280],
                plato_coord=k_vec,
                novelty=resid_norm,
            )
        )
        if len(self.episodes) > 32:
            self.episodes = self.episodes[-32:]

        return {
            "active_rank": len(self.basis),
            "max_rank": self.max_rank,
            "novelty": round(resid_norm, 4),
            "subspace_expanded": expanded,
            "fast_weight_spectral_norm": round(top_sv, 4),
            "episode_count": len(self.episodes),
        }

    def retrieve_resonant_context(self, h_query: np.ndarray, *, top_k: int = 3) -> List[PlatoEpisode]:
        """Recall past turns by cosine resonance inside the Plato spectral chart + fast-weight map."""
        if not self.episodes or not self.basis:
            return []
        q_coord, _ = self.project(h_query)
        q_mapped = q_coord + 0.35 * _fmv(self.m_fast, q_coord)
        qn = max(1e-9, float(np.linalg.norm(q_mapped)))
        scored: List[Tuple[float, PlatoEpisode]] = []
        for ep in self.episodes:
            en = max(1e-9, float(np.linalg.norm(ep.plato_coord)))
            cos_sim = float(np.dot(q_mapped, ep.plato_coord)) / (qn * en)
            scored.append((cos_sim, ep))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [ep for sim, ep in scored[:top_k] if sim > 0.15]

    def save_checkpoint(self) -> PlatoFastWeightCheckpoint:
        mat = np.vstack(self.basis).copy() if self.basis else np.zeros((0, self.hidden_dim), dtype=np.float64)
        ckpt = PlatoFastWeightCheckpoint(
            basis_cols=len(self.basis),
            basis_matrix=mat,
            m_fast=self.m_fast.copy(),
            episode_count=len(self.episodes),
        )
        self.checkpoints.append(ckpt)
        return ckpt

    def rollback_last(self) -> bool:
        if not self.checkpoints:
            return False
        ckpt = self.checkpoints.pop()
        self.basis = [ckpt.basis_matrix[i].copy() for i in range(ckpt.basis_cols)]
        self.m_fast = ckpt.m_fast.copy()
        self.episodes = self.episodes[: ckpt.episode_count]
        return True

    def status(self) -> Dict[str, Any]:
        s_vals = np.linalg.svd(self.m_fast, compute_uv=False)
        top_sv = float(s_vals[0]) if s_vals.size else 0.0
        return {
            "hidden_dim": self.hidden_dim,
            "active_rank": len(self.basis),
            "max_rank": self.max_rank,
            "total_subspace_expansions": self.total_subspace_expansions,
            "last_novelty": round(self.last_novelty, 4),
            "fast_weight_spectral_norm": round(top_sv, 4),
            "episode_count": len(self.episodes),
            "checkpoint_count": len(self.checkpoints),
        }


class PlatoNeuralCore:
    """Complete conversational PRIME mind coupling Qwen3 MLX, Plato Fast-Weights, and Skydive prompts."""

    def __init__(
        self,
        *,
        backend: Optional[NeuralTextBackend] = None,
        model_id: str = DEFAULT_PRIMARY_MODEL,
        use_headless_mock: bool = False,
    ) -> None:
        if backend is not None:
            self.backend = backend
        elif use_headless_mock:
            self.backend = DeterministicHeadlessBackend()
        else:
            self.backend = MlxQwenNeuralBackend(model_id=model_id)
        self.plato_mem = PlatoSpectralFastWeightMemory(self.backend.hidden_dim)
        self.history: List[Dict[str, str]] = []
        self.turn_counter = 0

    def switch_model(self, model_id: str) -> Dict[str, Any]:
        clean = str(model_id or DEFAULT_PRIMARY_MODEL).strip()
        if clean != getattr(self.backend, "model_id", ""):
            self.backend = MlxQwenNeuralBackend(model_id=clean)
            self.plato_mem = PlatoSpectralFastWeightMemory(self.backend.hidden_dim)
        return {"ok": True, "model_id": self.backend.model_id}

    def _build_messages(
        self,
        user_text: str,
        *,
        resonant: List[PlatoEpisode],
        skydive_context: str = "",
        enable_skydive: bool = True,
    ) -> List[Dict[str, str]]:
        sys_parts = [
            "/no_think",
            "You are PRIME — a warm, thoughtful, genuinely present AI partner talking directly with the user in real time.",
            "Keep your spoken responses natural, conversational, concise (usually 1 to 4 crisp sentences unless the user asks for depth), and human.",
            "Do NOT use emojis, markdown formatting bullets, asterisks, headers, or robotic telemetry numbers unless specifically asked.",
        ]
        if enable_skydive:
            sys_parts.append(
                "You have real asynchronous Skydive background tools (search_workspace, read_file, write_note, kin_status, web_research, list_files). "
                "NEVER claim you already read or checked a file unless its contents appear under Completed background Skydive findings below! "
                "Whenever the user asks you to read, check, search, list, write, or research something, say warmly in 1-2 short sentences that you are checking it right now, "
                "and ALWAYS end your reply with a new line containing the exact tag:\n"
                "[SKYDIVE:{\"tool\":\"read_file|search_workspace|write_note|kin_status|web_research|list_files\",\"arg\":\"...\"}]"
            )
        if resonant:
            mem_lines = [f"- Earlier (turn {ep.turn_id}): User asked '{ep.user_text[:90]}' -> You said '{ep.assistant_text[:90]}'" for ep in resonant]
            sys_parts.append("Relevant live conversational context from your Plato subspace memory:\n" + "\n".join(mem_lines))
        if skydive_context:
            sys_parts.append("Completed background Skydive findings available to weave naturally into conversation:\n" + skydive_context[:1600])

        msgs: List[Dict[str, str]] = [{"role": "system", "content": "\n\n".join(sys_parts)}]
        msgs.extend(self.history[-8:])
        msgs.append({"role": "user", "content": user_text})
        return msgs

    def stream_turn_sentences(
        self,
        user_text: str,
        *,
        skydive_context: str = "",
        enable_skydive: bool = True,
        max_tokens: int = 240,
        temperature: float = 0.68,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Stream token deltas + complete spoken clauses + final Plato update + Skydive calls."""
        t0 = time.perf_counter()
        self.turn_counter += 1
        clean_user = " ".join(str(user_text or "").strip().split())
        h_user = self.backend.probe_hidden_vector(clean_user)
        resonant = self.plato_mem.retrieve_resonant_context(h_user, top_k=3)
        messages = self._build_messages(
            clean_user,
            resonant=resonant,
            skydive_context=skydive_context,
            enable_skydive=enable_skydive,
        )

        raw_chunks: List[str] = []
        spoken_buf = ""
        in_skydive_tag = False
        first_token_ms: Optional[float] = None
        token_count = 0

        for tok in self.backend.stream_chat_tokens(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            cancel_event=cancel_event,
        ):
            if cancel_event is not None and cancel_event.is_set():
                break
            token_count += 1
            if first_token_ms is None:
                first_token_ms = (time.perf_counter() - t0) * 1000.0
            raw_chunks.append(tok)

            # Hold back any `[SKYDIVE:...]` directive from spoken deltas/audio!
            combined_tail = spoken_buf + tok
            if "[SKYDIVE:" in combined_tail:
                pre, _rest = combined_tail.split("[SKYDIVE:", 1)
                spoken_buf = pre
                in_skydive_tag = True
            elif in_skydive_tag:
                continue
            else:
                spoken_buf = combined_tail
                clean_delta = tok.replace("*", "").replace("#", "")
                if clean_delta:
                    yield {"event": "text_delta", "text": clean_delta}

                # Flush natural sentence boundary for immediate voice synthesis
                m_sent = re.search(r"(.{20,}?[.!?](?:\s|$))", spoken_buf)
                if m_sent:
                    sentence = sanitize_for_speech(m_sent.group(1))
                    spoken_buf = spoken_buf[m_sent.end() :]
                    if sentence:
                        yield {"event": "sentence", "text": sentence}

        # Flush final trailing spoken clause
        tail_clean = sanitize_for_speech(spoken_buf)
        if tail_clean and (cancel_event is None or not cancel_event.is_set()):
            yield {"event": "sentence", "text": tail_clean}

        full_raw = "".join(raw_chunks)
        full_spoken = sanitize_for_speech(full_raw)
        skydive_calls = extract_skydive_calls(full_raw) if enable_skydive else []
        if enable_skydive and not skydive_calls:
            # Safety-net Skydive trigger if model spoke naturally about a requested doc/URL without tagging
            m_url = re.search(r"(https?://\S+)", clean_user)
            m_doc = re.search(r"([A-Za-z0-9_/\-]+\.(?:md|py|ts|tsx|json|html|txt))", clean_user)
            ul = clean_user.lower()
            if m_url:
                skydive_calls = [{"tool": "web_research", "arg": m_url.group(1)}]
            elif m_doc:
                skydive_calls = [{"tool": "read_file", "arg": m_doc.group(1)}]
            elif any(w in ul for w in ("search the workspace", "search workspace", "look up", "research", "check kin")):
                topic = " ".join(clean_user.split()[-4:])
                skydive_calls = [{"tool": "kin_status" if "kin" in ul else "search_workspace", "arg": topic}]

        self.history.append({"role": "user", "content": clean_user})
        if full_spoken:
            self.history.append({"role": "assistant", "content": full_spoken})
        self.history = self.history[-16:]

        # Update real Plato's Key spectral subspace & fast weights with reply vector
        h_reply = self.backend.probe_hidden_vector(full_spoken) if full_spoken else h_user
        plato_stat = self.plato_mem.observe_and_adapt(
            h_user,
            h_reply,
            turn_id=self.turn_counter,
            user_text=clean_user,
            assistant_text=full_spoken,
        )

        total_ms = (time.perf_counter() - t0) * 1000.0
        yield {
            "event": "turn_complete",
            "reply_spoken": full_spoken,
            "skydive_calls": skydive_calls,
            "plato": plato_stat,
            "metrics": {
                "model_id": getattr(self.backend, "model_id", "unknown"),
                "ttft_ms": round(first_token_ms or total_ms, 1),
                "total_ms": round(total_ms, 1),
                "tokens": token_count,
                "tok_per_s": round(float(token_count) / max(0.001, total_ms / 1000.0), 1),
                "cancelled": bool(cancel_event is not None and cancel_event.is_set()),
            },
        }
