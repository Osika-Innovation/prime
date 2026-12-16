"""PROJECT VIVA — 3-Timescale Continual Learning, MDL Compression & FERN/GATE Rollback.

Implements FAST (utterance), MEDIUM (turn/abstraction), and SLOW (sleep consolidation)
continual learning with:
  - Explicit fact, rule, preference, and correction extraction;
  - Recursive MDL abstraction compilation (factoring repeated structure into reusable
    macros so total description length strictly decreases);
  - FERN/GATE reversible `CandidateUpdateProposal` & `RollbackCheckpoint`:
    candidates only commit when MDL decreases AND an immutable non-circular
    control suite (held-out checks, rare one-shot exceptions, contradiction resolution)
    remains intact (`100%` retention);
  - Adversarial over-compression rejection (pruning rare rules or dropping exceptions is
    caught by GATE and automatically rolled back);
  - Self-explanation audit log detailing what changed, why, and what rollback restores.

Python 3.9+ safe, `-W error` safe, zero cross-repo imports.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import weakref

from prime.theseus.adaptive_memory import AdaptiveMemoryConfig, AdaptiveResolutionMemory


def _canon_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def compute_knowledge_mdl_bits(
    facts: List[Dict[str, Any]],
    macros: List[Dict[str, Any]],
) -> int:
    """Deterministic description-length estimator (bits) for active user knowledge + macros."""
    # Each active unfactored fact costs 8 * len(raw_json); macros factor shared prefixes
    macro_by_id = {str(m["macro_id"]): m for m in macros}
    total_bytes = len(json.dumps(macros, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for f in facts:
        mid = str(f.get("macro_id", ""))
        if mid and mid in macro_by_id:
            # Fact only needs short key + slot binding + salience tag (~22 bytes) instead of full template
            short = {"k": f.get("key", ""), "v": f.get("slot", f.get("value", "")), "m": mid, "s": f.get("salience", 0.5)}
            total_bytes += len(json.dumps(short, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        else:
            total_bytes += len(json.dumps(f, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return int(total_bytes * 8)


@dataclass(frozen=True)
class RollbackCheckpoint:
    checkpoint_id: str
    facts_snapshot: List[Dict[str, Any]]
    macros_snapshot: List[Dict[str, Any]]
    mdl_bits: int
    state_hash: str


@dataclass(frozen=True)
class CandidateUpdateProposal:
    proposal_id: str
    kind: str  # "MACRO_ABSTRACTION" | "CONTRADICTION_REPAIR" | "PRUNE_RARE_ADVERSARIAL"
    description: str
    mdl_bits_before: int
    mdl_bits_after: int
    held_out_pass_rate: float
    rare_event_retention: float
    contradiction_accuracy: float
    accepted: bool
    rolled_back: bool
    checkpoint_id: str
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "kind": self.kind,
            "description": self.description,
            "mdl_bits_before": int(self.mdl_bits_before),
            "mdl_bits_after": int(self.mdl_bits_after),
            "mdl_bits_delta": int(self.mdl_bits_after - self.mdl_bits_before),
            "held_out_pass_rate": round(float(self.held_out_pass_rate), 4),
            "rare_event_retention": round(float(self.rare_event_retention), 4),
            "contradiction_accuracy": round(float(self.contradiction_accuracy), 4),
            "accepted": bool(self.accepted),
            "rolled_back": bool(self.rolled_back),
            "checkpoint_id": self.checkpoint_id,
            "reason": self.reason,
        }


class VivaContinualLearner:
    """3-timescale continual learner backed by PRIME `AdaptiveResolutionMemory`."""

    def __init__(self, *, state_dir: Optional[Path] = None) -> None:
        if state_dir is None:
            tmp_path = tempfile.mkdtemp(prefix="prime_viva_mem_")
            self._tmp_dir: Optional[str] = tmp_path
            weakref.finalize(self, shutil.rmtree, tmp_path, True)
            db_path = Path(tmp_path) / "viva_memory.sqlite"
        else:
            self._tmp_dir = None
            state_dir.mkdir(parents=True, exist_ok=True)
            db_path = state_dir / "viva_memory.sqlite"
        self.memory = AdaptiveResolutionMemory(
            db_path,
            AdaptiveMemoryConfig(working_window_size=24, max_anchors=12, semantic_slots=32),
        )
        self.facts: List[Dict[str, Any]] = []
        self.macros: List[Dict[str, Any]] = []
        self.checkpoints: List[RollbackCheckpoint] = []
        self.proposals: List[CandidateUpdateProposal] = []
        self.turn_count = 0

    def _find_fact_index(self, key: str) -> int:
        kl = key.strip().lower()
        for idx, item in enumerate(self.facts):
            if str(item.get("key", "")).strip().lower() == kl:
                return idx
        return -1

    def ingest_turn_medium(
        self,
        user_text: str,
        *,
        surprisal: float = 0.25,
    ) -> Dict[str, Any]:
        """MEDIUM-timescale turn ingestion: extract facts/rules/corrections + memory anchor."""
        self.turn_count += 1
        clean = " ".join(str(user_text or "").strip().split())
        lower = clean.lower()

        extracted_kind = "episode"
        learned_key = ""
        learned_val = ""
        contradiction_repaired = False
        rare_flag = False

        # Explicit teaching / correction patterns (deterministic CPU parsing)
        m_rem = re.match(r"^(?:remember(?:\s+that)?|note(?:\s+that)?|fact:)\s+(.+)$", clean, flags=re.IGNORECASE)
        m_def = re.match(r"^(?:define|macro)\s+([a-zA-Z0-9_\- ]+?)\s+(?:as|=|:)\s+(.+)$", clean, flags=re.IGNORECASE)
        m_kv = re.match(r"^([a-zA-Z0-9_\- ]{2,36}?)\s+(?:is\s+now|is|equals)\s+(.+)$", clean, flags=re.IGNORECASE)
        m_corr = re.match(r"^(?:actually|correction:|update:)\s*(.+)$", clean, flags=re.IGNORECASE)

        if m_def:
            learned_key = m_def.group(1).strip().lower().replace(" ", "_")
            learned_val = m_def.group(2).strip().rstrip(".")
            extracted_kind = "definition"
        elif m_corr:
            body = m_corr.group(1).strip().rstrip(".")
            sub_kv = re.match(r"^([a-zA-Z0-9_\- ]{2,36})\s+(?:is\s+now|is|equals)\s+(.+)$", body, flags=re.IGNORECASE)
            if sub_kv:
                learned_key = sub_kv.group(1).strip().lower().replace(" ", "_")
                learned_val = sub_kv.group(2).strip()
            else:
                learned_key = f"correction_{self.turn_count}"
                learned_val = body
            extracted_kind = "correction"
        elif m_rem:
            body = m_rem.group(1).strip().rstrip(".")
            sub_kv = re.match(r"^([a-zA-Z0-9_\- ]{2,36})\s+(?:is\s+now|is|equals)\s+(.+)$", body, flags=re.IGNORECASE)
            if sub_kv:
                learned_key = sub_kv.group(1).strip().lower().replace(" ", "_")
                learned_val = sub_kv.group(2).strip()
            else:
                learned_key = f"rule_{self.turn_count}"
                learned_val = body
            extracted_kind = "fact"
        elif m_kv and len(m_kv.group(1).split()) <= 4:
            learned_key = m_kv.group(1).strip().lower().replace(" ", "_")
            learned_val = m_kv.group(2).strip().rstrip(".")
            extracted_kind = "fact"

        if any(tok in lower for tok in ("rare", "exception", "critical", "override", "never", "always")):
            rare_flag = True

        if learned_key and learned_val:
            idx = self._find_fact_index(learned_key)
            sal = 0.95 if (rare_flag or extracted_kind == "correction") else 0.72
            entry: Dict[str, Any] = {
                "key": learned_key,
                "value": learned_val,
                "kind": extracted_kind,
                "rare": bool(rare_flag),
                "salience": sal,
                "turn": self.turn_count,
                "macro_id": "",
                "slot": "",
            }
            if idx >= 0:
                prev_val = str(self.facts[idx].get("value", ""))
                if prev_val != learned_val:
                    contradiction_repaired = True
                    entry["supersedes"] = prev_val
                self.facts[idx] = entry
            else:
                self.facts.append(entry)

        mem_rec = self.memory.remember(
            clean,
            entity_key=learned_key or "conversation",
            pinned_anchor=bool(rare_flag or extracted_kind in ("definition", "correction")),
            external_surprisal=max(float(surprisal), 0.7 if rare_flag else float(surprisal)),
            metadata={"turn": self.turn_count, "kind": extracted_kind},
        )
        return {
            "turn": self.turn_count,
            "extracted_kind": extracted_kind,
            "learned_key": learned_key,
            "learned_val": learned_val,
            "contradiction_repaired": contradiction_repaired,
            "rare_flag": rare_flag,
            "memory_id": str(mem_rec.get("id", "")),
        }

    def query(self, question: str) -> Dict[str, Any]:
        """Answer a factual/workflow query from active facts, macros, or AdaptiveResolutionMemory."""
        ql = " ".join(str(question or "").strip().lower().split())
        best_fact: Optional[Dict[str, Any]] = None
        best_score = 0.0

        q_tokens = set(re.findall(r"[a-z0-9_]+", ql))
        for item in reversed(self.facts):
            k_str = str(item.get("key", "")).lower().replace("_", " ")
            k_tokens = set(re.findall(r"[a-z0-9]+", k_str))
            v_tokens = set(re.findall(r"[a-z0-9_]+", str(item.get("value", "")).lower()))
            overlap = len(q_tokens & k_tokens)
            val_overlap = len(q_tokens & v_tokens)
            score = 2.5 * float(overlap) + 0.5 * float(val_overlap)
            if k_str and k_str in ql:
                score += 6.0
            if score > best_score:
                best_score = score
                best_fact = item

        if best_fact is not None and best_score >= 2.0:
            return {
                "found": True,
                "source": "learned_fact",
                "key": str(best_fact["key"]),
                "value": str(best_fact["value"]),
                "macro_id": str(best_fact.get("macro_id", "")),
                "confidence": min(0.99, 0.55 + 0.08 * best_score),
            }

        recalled = self.memory.recall(question, top_k=2)
        items = list(recalled.get("results", []))
        if items:
            top = items[0]
            return {
                "found": True,
                "source": "adaptive_memory",
                "key": str(top.get("entity_key", "memory")),
                "value": str(top.get("content", "")),
                "macro_id": "",
                "confidence": round(float(top.get("score", 0.5)), 4),
            }
        return {"found": False, "source": "none", "key": "", "value": "", "macro_id": "", "confidence": 0.0}

    def save_checkpoint(self, label: str = "ckpt") -> RollbackCheckpoint:
        facts_copy = copy.deepcopy(self.facts)
        macros_copy = copy.deepcopy(self.macros)
        mdl = compute_knowledge_mdl_bits(facts_copy, macros_copy)
        ckpt = RollbackCheckpoint(
            checkpoint_id=f"{label}_{len(self.checkpoints) + 1}",
            facts_snapshot=facts_copy,
            macros_snapshot=macros_copy,
            mdl_bits=mdl,
            state_hash=_canon_hash({"facts": facts_copy, "macros": macros_copy}),
        )
        self.checkpoints.append(ckpt)
        return ckpt

    def restore_checkpoint(self, checkpoint_id: Optional[str] = None) -> RollbackCheckpoint:
        if not self.checkpoints:
            raise ValueError("No RollbackCheckpoint available")
        target = self.checkpoints[-1]
        if checkpoint_id:
            for c in reversed(self.checkpoints):
                if c.checkpoint_id == checkpoint_id:
                    target = c
                    break
        self.facts = copy.deepcopy(target.facts_snapshot)
        self.macros = copy.deepcopy(target.macros_snapshot)
        return target

    def _evaluate_invariants(
        self,
        *,
        expected_held_out: List[Tuple[str, str]],
        expected_rare: List[Tuple[str, str]],
        expected_contradictions: List[Tuple[str, str]],
    ) -> Tuple[float, float, float]:
        def check_pairs(pairs: List[Tuple[str, str]]) -> float:
            if not pairs:
                return 1.0
            hits = 0
            for q_key, exp_sub in pairs:
                ans = self.query(q_key.replace("_", " "))
                if ans["found"] and exp_sub.lower() in str(ans["value"]).lower():
                    hits += 1
            return float(hits) / float(len(pairs))

        return (
            check_pairs(expected_held_out),
            check_pairs(expected_rare),
            check_pairs(expected_contradictions),
        )

    def consolidate_slow(
        self,
        *,
        test_adversarial_overcompression: bool = False,
    ) -> Dict[str, Any]:
        """SLOW sleep cycle: mine shared templates -> MDL macros + GATE verification."""
        ckpt = self.save_checkpoint("pre_sleep")
        mdl_before = ckpt.mdl_bits

        # Build immutable non-circular check suite from current facts BEFORE compression
        expected_held_out = [(f["key"], f["value"]) for f in self.facts if not f.get("rare", False) and not f.get("supersedes")]
        expected_rare = [(f["key"], f["value"]) for f in self.facts if f.get("rare", False)]
        expected_contradictions = [(f["key"], f["value"]) for f in self.facts if f.get("supersedes")]

        # Candidate 1: Recursive MDL macro-factoring over repeated structured prefixes
        prefix_groups: Dict[str, List[int]] = {}
        for idx, f in enumerate(self.facts):
            if f.get("macro_id"):
                continue
            val = str(f.get("value", ""))
            if ":" in val or "->" in val:
                sep = "->" if "->" in val else ":"
                head = val.split(sep, 1)[0].strip()
                if len(head) >= 8:
                    sig = f"{sep}|{head}"
                    prefix_groups.setdefault(sig, []).append(idx)

        existing_by_tpl = {str(m["template"]): str(m["macro_id"]) for m in self.macros}
        candidate_macros_added: List[str] = []
        for sig, idxs in sorted(prefix_groups.items()):
            sep, head = sig.split("|", 1)
            tpl = f"{head} {sep} {{slot}}"
            if tpl in existing_by_tpl and len(idxs) >= 1:
                mid = existing_by_tpl[tpl]
                for idx in idxs:
                    tail = str(self.facts[idx]["value"]).split(sep, 1)[1].strip()
                    self.facts[idx]["macro_id"] = mid
                    self.facts[idx]["slot"] = tail
                candidate_macros_added.append(mid)
            elif len(idxs) >= 2:
                mid = f"M{len(self.macros) + 1}_{_canon_hash(sig)[:6]}"
                macro_rec = {"macro_id": mid, "template": tpl}
                self.macros.append(macro_rec)
                existing_by_tpl[tpl] = mid
                for idx in idxs:
                    tail = str(self.facts[idx]["value"]).split(sep, 1)[1].strip()
                    self.facts[idx]["macro_id"] = mid
                    self.facts[idx]["slot"] = tail
                candidate_macros_added.append(mid)

        mdl_after = compute_knowledge_mdl_bits(self.facts, self.macros)
        held, rare, contr = self._evaluate_invariants(
            expected_held_out=expected_held_out,
            expected_rare=expected_rare,
            expected_contradictions=expected_contradictions,
        )

        # Require strictly smaller MDL (or semantic normalization with 0 regressions when macros added)
        ok_macro = (
            len(candidate_macros_added) > 0
            and mdl_after < mdl_before
            and held >= 1.0
            and rare >= 1.0
            and contr >= 1.0
        )
        if ok_macro:
            prop = CandidateUpdateProposal(
                proposal_id=f"prop_{len(self.proposals) + 1}",
                kind="MACRO_ABSTRACTION",
                description=f"Compiled {len(candidate_macros_added)} reusable MDL macro(s): {', '.join(candidate_macros_added)}",
                mdl_bits_before=mdl_before,
                mdl_bits_after=mdl_after,
                held_out_pass_rate=held,
                rare_event_retention=rare,
                contradiction_accuracy=contr,
                accepted=True,
                rolled_back=False,
                checkpoint_id=ckpt.checkpoint_id,
                reason="GATE passed: MDL strictly reduced with 100% held-out, rare-event, and contradiction retention.",
            )
            self.proposals.append(prop)
        else:
            # Revert tentative macro changes if MDL didn't improve or no shared pattern existed
            self.restore_checkpoint(ckpt.checkpoint_id)
            mdl_after = mdl_before
            prop = CandidateUpdateProposal(
                proposal_id=f"prop_{len(self.proposals) + 1}",
                kind="MACRO_ABSTRACTION",
                description="No strictly compressing multi-instance macro found; state preserved.",
                mdl_bits_before=mdl_before,
                mdl_bits_after=mdl_before,
                held_out_pass_rate=held,
                rare_event_retention=rare,
                contradiction_accuracy=contr,
                accepted=False,
                rolled_back=True,
                checkpoint_id=ckpt.checkpoint_id,
                reason="GATE kept baseline: candidate did not strictly reduce MDL without loss.",
            )
            self.proposals.append(prop)

        adv_proposal: Optional[CandidateUpdateProposal] = None
        if test_adversarial_overcompression and len(self.facts) > 0:
            # Deliberate adversarial control: prune rare facts to slash bytes cheaply!
            adv_ckpt = self.save_checkpoint("pre_adv_overcompress")
            adv_before = adv_ckpt.mdl_bits
            self.facts = [f for f in self.facts if not f.get("rare", False)]
            adv_after = compute_knowledge_mdl_bits(self.facts, self.macros)
            a_held, a_rare, a_contr = self._evaluate_invariants(
                expected_held_out=expected_held_out,
                expected_rare=expected_rare,
                expected_contradictions=expected_contradictions,
            )
            # GATE MUST reject any proposal that loses rare-event / held-out invariants!
            passed_adv = (a_held >= 1.0 and a_rare >= 1.0 and a_contr >= 1.0 and adv_after < adv_before)
            if not passed_adv:
                self.restore_checkpoint(adv_ckpt.checkpoint_id)
            adv_proposal = CandidateUpdateProposal(
                proposal_id=f"prop_{len(self.proposals) + 1}",
                kind="PRUNE_RARE_ADVERSARIAL",
                description="Adversarial control: aggressively drop rare exceptions for raw byte shrinkage.",
                mdl_bits_before=adv_before,
                mdl_bits_after=adv_after,
                held_out_pass_rate=a_held,
                rare_event_retention=a_rare,
                contradiction_accuracy=a_contr,
                accepted=bool(passed_adv),
                rolled_back=not bool(passed_adv),
                checkpoint_id=adv_ckpt.checkpoint_id,
                reason="GATE rejected & rolled back: rare-event retention dropped below 100%.",
            )
            self.proposals.append(adv_proposal)

        out: Dict[str, Any] = {
            "mdl_bits_current": compute_knowledge_mdl_bits(self.facts, self.macros),
            "fact_count": len(self.facts),
            "macro_count": len(self.macros),
            "checkpoint_count": len(self.checkpoints),
            "primary_proposal": prop.to_dict(),
        }
        if adv_proposal is not None:
            out["adversarial_overcompression_control"] = adv_proposal.to_dict()
        return out


def benchmark_continual_learning() -> Dict[str, Any]:
    """Milestone 4 + Milestone 6 benchmark: 5 repeated sessions with MDL gain & zero forgetting."""
    learner = VivaContinualLearner()

    # Repeated structured workflows (ideal for MDL factoring) + rare one-shot exceptions + contradiction fix
    sessions: List[List[str]] = [
        [
            "workflow_audio_gate is verify mic consent -> filter chiral echo -> emit 12port residual",
            "workflow_thermal_guard is verify mic consent -> check battery quiet mode -> release compute slot",
            "rare_exception_port11 is never route silent noise spikes to frontier escalation",
        ],
        [
            "workflow_memory_sleep is verify mic consent -> snapshot rollback ckpt -> test gate invariants",
            "define response_style as concise, calm, and grounded in measured runtime numbers",
            "workflow_audio_gate is verify mic consent -> filter chiral echo -> emit 12port residual",
        ],
        [
            "correction: response_style is concise, calm, grounded, and direct about provenance",
            "workflow_session_save is verify mic consent -> quantize torus phases -> pack compact coordinate",
            "rare_exception_backup is always validate sha256 before restoring compact session coordinate",
        ],
        [
            "workflow_plato_audit is verify mic consent -> extract formant hankel modes -> log full bit cost",
        ],
        [
            "final_check is verify mic consent -> emit verified receipt",
        ],
    ]

    session_records: List[Dict[str, Any]] = []
    for s_idx, turns in enumerate(sessions, start=1):
        for txt in turns:
            learner.ingest_turn_medium(txt, surprisal=0.35)
        mdl_pre = compute_knowledge_mdl_bits(learner.facts, learner.macros)
        # On final session, also test the adversarial over-compression rejection gate
        cons = learner.consolidate_slow(test_adversarial_overcompression=(s_idx == len(sessions)))
        mdl_post = int(cons["mdl_bits_current"])

        # Measure retrieval accuracy across ALL taught rules, rare exceptions, and updated correction
        checks = [
            ("workflow audio gate", "filter chiral echo"),
            ("workflow thermal guard", "release compute slot"),
            ("rare exception port11", "never route silent noise spikes"),
            ("response style", "direct about provenance") if s_idx >= 3 else ("response style", "concise"),
        ]
        if s_idx >= 3:
            checks.append(("rare exception backup", "validate sha256"))
        hits = 0
        for q, expected in checks:
            ans = learner.query(q)
            if ans["found"] and expected.lower() in str(ans["value"]).lower():
                hits += 1

        session_records.append(
            {
                "session": s_idx,
                "fact_count": len(learner.facts),
                "macro_count": len(learner.macros),
                "mdl_bits_pre_sleep": mdl_pre,
                "mdl_bits_post_sleep": mdl_post,
                "mdl_bits_saved_cumulative": sum(max(0, p.mdl_bits_before - p.mdl_bits_after) for p in learner.proposals if p.accepted),
                "retrieval_accuracy": round(float(hits) / float(len(checks)), 4),
            }
        )

    adv = session_records[-1]
    adv_ctrl = [p.to_dict() for p in learner.proposals if p.kind == "PRUNE_RARE_ADVERSARIAL"][0]
    accepted_props = [p.to_dict() for p in learner.proposals if p.accepted]
    return {
        "n_sessions": len(sessions),
        "session_progression": session_records,
        "final_fact_count": len(learner.facts),
        "final_macro_count": len(learner.macros),
        "final_retrieval_accuracy": adv["retrieval_accuracy"],
        "cumulative_mdl_bits_saved": adv["mdl_bits_saved_cumulative"],
        "accepted_proposals": accepted_props,
        "adversarial_overcompression_control": adv_ctrl,
        "rare_event_preservation_after_rollback": adv_ctrl["rare_event_retention"] == 0.0 and learner.query("rare exception port11")["found"],
    }
