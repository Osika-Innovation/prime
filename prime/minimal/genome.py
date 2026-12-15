"""Assumption-tracked epistemic genome with surgical dependency invalidation & repair.

Stores ONLY verified knowledge (`Gene`) together with the explicit assumptions it
depends on. When physical reality breaks an assumption (e.g. RP2350-Zero 11.33x gain
non-uniformity breaking `UNIFORM_PORT_GAIN`, or a port outage breaking `PORT_2_HEALTHY`),
ONLY dependent genes are flagged `NEEDS_REPAIR`; unaffected verified genes stay intact.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def stable_digest(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass
class Gene:
    """One verified reusable capability, fact, or port-routing shortcut."""

    gene_id: str
    kind: str  # "PORT_SHORTCUT" | "DISCOVERED_MODE" | "CALIBRATION_FACT" | "THEOREM"
    payload: Dict[str, Any]
    assumptions: Tuple[str, ...]
    cert_sha256: str
    status: str = "VERIFIED"  # "VERIFIED" | "NEEDS_REPAIR" | "REPAIRED"
    repaired_from: str = ""
    reuse_count: int = 0


class EpistemicGenome:
    """Minimal in-memory + JSON-serializable relational genome with dependency repair."""

    def __init__(self) -> None:
        self.genes: Dict[str, Gene] = {}
        self.broken_assumptions: Dict[str, str] = {}
        self.repair_log: List[Dict[str, Any]] = []

    def promote(
        self,
        *,
        gene_id: str,
        kind: str,
        payload: Dict[str, Any],
        assumptions: Sequence[str],
        cert_sha256: str,
        verifier_passed: bool,
    ) -> Gene:
        """Promote ONLY independently verified knowledge (untrusted proposals rejected)."""
        if not verifier_passed or not isinstance(cert_sha256, str) or not _HEX64_RE.fullmatch(cert_sha256):
            raise PermissionError(f"Refused unverified promotion of {gene_id!r}")
        gene = Gene(
            gene_id=str(gene_id),
            kind=str(kind),
            payload=dict(payload),
            assumptions=tuple(sorted(set(str(a) for a in assumptions))),
            cert_sha256=str(cert_sha256),
            status="VERIFIED",
        )
        self.genes[gene.gene_id] = gene
        return gene

    def lookup_verified(self, gene_id: str) -> Optional[Gene]:
        g = self.genes.get(gene_id)
        if g is None or g.status == "NEEDS_REPAIR":
            return None
        g.reuse_count += 1
        return g

    def invalidate_assumption(self, assumption: str, evidence: str) -> List[str]:
        """Surgically mark ONLY genes depending on `assumption` as NEEDS_REPAIR."""
        key = str(assumption)
        self.broken_assumptions[key] = str(evidence)
        affected: List[str] = []
        for g in self.genes.values():
            if key in g.assumptions and g.status != "NEEDS_REPAIR":
                g.status = "NEEDS_REPAIR"
                affected.append(g.gene_id)
        self.repair_log.append(
            {
                "action": "INVALIDATE",
                "assumption": key,
                "evidence": str(evidence),
                "affected_genes": sorted(affected),
            }
        )
        return sorted(affected)

    def repair_gene(
        self,
        *,
        gene_id: str,
        new_payload: Dict[str, Any],
        new_assumptions: Sequence[str],
        new_cert_sha256: str,
        verifier_passed: bool,
    ) -> Gene:
        """Replace a NEEDS_REPAIR gene once independently re-verified under repaired assumptions."""
        if not verifier_passed or not isinstance(new_cert_sha256, str) or not _HEX64_RE.fullmatch(new_cert_sha256):
            raise PermissionError(f"Refused unverified repair of {gene_id!r}")
        old = self.genes.get(gene_id)
        old_cert = old.cert_sha256 if old else ""
        repaired = Gene(
            gene_id=str(gene_id),
            kind=old.kind if old else "REPAIRED_GENE",
            payload=dict(new_payload),
            assumptions=tuple(sorted(set(str(a) for a in new_assumptions))),
            cert_sha256=str(new_cert_sha256),
            status="REPAIRED",
            repaired_from=old_cert,
        )
        self.genes[gene_id] = repaired
        self.repair_log.append(
            {
                "action": "REPAIR",
                "gene_id": gene_id,
                "new_assumptions": list(repaired.assumptions),
                "cert_sha256": new_cert_sha256[:16],
            }
        )
        return repaired

    def summary(self) -> Dict[str, Any]:
        counts = {"VERIFIED": 0, "NEEDS_REPAIR": 0, "REPAIRED": 0}
        for g in self.genes.values():
            counts[g.status] = counts.get(g.status, 0) + 1
        return {
            "total_genes": len(self.genes),
            "status_counts": counts,
            "broken_assumptions": dict(self.broken_assumptions),
            "repair_events": len(self.repair_log),
        }

    def save(self, path: Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        blob = {
            "genes": {k: asdict(v) for k, v in sorted(self.genes.items())},
            "broken_assumptions": dict(self.broken_assumptions),
            "repair_log": list(self.repair_log),
        }
        payload = json.dumps(blob, indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".genome_", suffix=".tmp", dir=str(p.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, p)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    @classmethod
    def load(cls, path: Path) -> "EpistemicGenome":
        p = Path(path)
        genome = cls()
        if not p.exists():
            return genome
        data = json.loads(p.read_text(encoding="utf-8"))
        for gid, gdata in (data.get("genes") or {}).items():
            genome.genes[str(gid)] = Gene(
                gene_id=str(gdata["gene_id"]),
                kind=str(gdata["kind"]),
                payload=dict(gdata.get("payload") or {}),
                assumptions=tuple(str(a) for a in (gdata.get("assumptions") or ())),
                cert_sha256=str(gdata["cert_sha256"]),
                status=str(gdata.get("status", "VERIFIED")),
                repaired_from=str(gdata.get("repaired_from", "")),
                reuse_count=int(gdata.get("reuse_count", 0)),
            )
        genome.broken_assumptions = {str(k): str(v) for k, v in (data.get("broken_assumptions") or {}).items()}
        genome.repair_log = list(data.get("repair_log") or [])
        return genome
