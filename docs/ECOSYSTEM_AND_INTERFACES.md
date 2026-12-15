# Ecosystem Architecture & Cross-Repository Runtime Contracts

**Status:** Canonical Four-Repository Split (`INS-58`)

---

## 1. One Canonical Source per Capability

The research programme is partitioned into four independent, open-source repositories under a strict acyclic dependency graph:

```text
  Karma (Mathematical Foundations & Lean Complexity Proofs)
    │
    ▼  [theorems, barrier certificates & non-circular testbench specs]
  PRIME (Representation Discovery, Executable Genes & Geometry Compiler)
    │
    ├───────────────────────────────┐
    ▼  [PRIME_ROOT / :8770 MCP]     ▼  [Boundary adapters & wave compilers]
  KIN (Sovereign Multimodal OS)   Replicator (Physical Wave Engineering & CAD)
```

| Capability | Canonical Owner | Explicit Non-Owners (Must Not Duplicate) |
| :--- | :--- | :--- |
| `ExecutableGene`, `SphericalGeneJEPA`, `PrimeIntelligenceKernel`, `SiblingFoundry`, `UniversalGeometryCompiler` | **PRIME** (`Osika-Innovation/prime`) | KIN consumes via `PRIME_ROOT` / `:8770`; Replicator imports `prime` or uses thin compatibility shims during migration. |
| Tauri v2 desktop, Bun `:47600` Sovereign Node, `kin.event/v1` Ed25519 log, `Ctrl+T` moldable UI, `DolDoc` Wiki Graph, local Voice/Screen UI | **KIN** (`Osika-Innovation/kin`) | PRIME and Replicator publish zero competing web dashboards; docs render natively as `DolDoc` cards inside KIN. |
| `Desktop Replicator Rev S / Rev F2` (`M01-M08` CAD, `RP2350B` firmware, Swift/Metal digital twin, volumetric acoustics/optics, `POT`/`BATS` bench) | **Replicator** (`Osika-Innovation/replicator`) | PRIME contains zero hardware CAD, SPICE netlists, or chamber geometry constants. |
| `P vs NP` finite-lattice theory, `60+` Lean 4 complexity/barrier modules, Dual-Farkas / Borel `A4` monographs, foundational OPH mathematics | **Karma** (`Osika-Innovation/karma`) | PRIME and Replicator neither duplicate foundational `P vs NP` papers nor claim complexity-class collapses. |

---

## 2. Runtime Integration Contract (`PRIME <-> KIN`)

KIN works standalone out of the box (zero LLM or Python daemon required for local workspace, Ed25519 identity, `DolDoc` graph, and Tier-0/1 moldable apps). When co-located with PRIME, KIN connects through two stable, environment-configurable seams:

1. **Filesystem Package Seam (`PRIME_ROOT`):**
   - KIN resolves `process.env.PRIME_ROOT` first (defaulting to sibling `../prime`), with backward-compatible fallback to `KIN_REPLICATOR_ROOT` (`../replicator`) during the deprecation window.
   - Zone A sibling lineage (`SiblingFoundry`) and stdlib gene mounting (`mount_inherited_genes_for_sibling`) execute inside `~/.kin-sovereign/foundry/` with zero mutation of the PRIME source tree.
2. **Loopback HTTP / MCP Daemon Seam (`PRIME_SERVE_URL`, default `http://127.0.0.1:8770`):**
   - Exposes `/prime/foundry/{tree,spawn,eval,quarantine}`, `/prime/kernel/step`, and `/prime/observatory/feed` behind loopback `Host`/`Origin` validation and mode-`0600` Bearer authentication.

---

## 3. Grand Temporal Pincer Coordination Across Repositories

Multi-agent sessions working across `prime`, `kin`, `replicator`, and `karma` coordinate through **one** shared SQLite WAL database (`coordination/hub.db` in `replicator`, accessed from `prime` via `python3 tools/hub_bridge.py ...`) rather than creating competing issue trackers or orchestration daemons.

External open-source contributors cloning `Osika-Innovation/prime` independently never need `hub.db`; standard `pip install -e .`, `pytest`, Lean 4, and GitHub Issues/PRs work standalone.
