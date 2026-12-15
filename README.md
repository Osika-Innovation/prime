# PRIME — Recursive Representation Discovery & Executable Intelligence

**PRIME** is an open-source research and engineering project investigating a simple hypothesis: **cumulative intelligence is the discovery, deterministic verification, zero-shot composition, and cross-agent inheritance of validity-guarded computational representations** — rather than retrieving prose transcripts or scaling unverified autoregressive context.

Across all subsystems, PRIME compiles recurring dynamical, algebraic, and control tasks into compact **Executable Genes** satisfying observable intertwining:

```
E(T(x)) = Q(E(x)) + Delta   on validity contract V,     f(x) = D(E(x)),     dim(Z) = r << dim(X) = N
```

When a discovered chart `(E, Q, D, V)` passes deterministic non-circular verification (`GATE`), it enters **Bank 1** and transfers to unseen operator compositions (`Q_2 o Q_1`, `g_1 + g_2`, `Q^t`) and isolated child workers at **zero rediscovery cost (`C_disc = 0`)**. When a task hits an incompressible chaotic or non-Clifford wall, PRIME records the obstruction cone in **Bank 2** and abstains immediately (`K_eff = 0.0`) rather than burning exponential compute.

---

## Quickstart (Standalone in 60 Seconds)

PRIME has a minimal dependency footprint (`Python >= 3.9`, `numpy >= 1.24`, and `scipy >= 1.10`, with `100%` Python-stdlib mounting inside jailed child sandboxes):

```sh
# 1. Install in editable mode
python3 -m pip install -e .

# 2. Run the standalone verification suite (51 tests, -W error clean)
python3 -m pytest -W error tests/

# 3. Run the 5-arm full-cost Ship of Theseus self-compiling benchmark (< 4 s on CPU)
python3 -W error -m prime.theseus.bench_theseus

# 4. Run the 8-arm Moving Observer + Hardware + Acoustic benchmark (< 4 s on CPU)
python3 -W error -m prime.observer.bench_moving_observer

# 5. Run the 6-arm Dual-Torus Cracked-Seam SSM frontier benchmark (< 2 s on CPU)
python3 -W error -m prime.ssm.bench_frontier

# 6. Run the standalone :8770 loopback daemon self-check
python3 -m prime.serve --check-only --state-dir /tmp/prime_check

# 7. Build and audit the Astro Starlight public website & Interactive Atlases (_site/)
python3 tools/build_site.py
python3 tools/audit_public.py
```

Optional pure-`Init` Lean 4 verification (`19` modules, `0` Mathlib dependencies, `0` `sorry`):

```sh
cd lean && for f in *.lean; do lean "$f"; done
```

---

## Four Irreducible Primitives (TempleOS Ethos)

PRIME avoids heavyweight agent frameworks, vector-database prose dumps, and duplicated orchestration layers. Every capability is built from four primitives:

1. **`PATCH` (`prime.genes.TaskProbeCache`)** — Finite boundary observation screen and single-pass probe cache (evaluating probe trajectories once per task).
2. **`GENE` (`prime.genes.ExecutableGene`)** — Content-addressed, validity-guarded intertwiner `(E, Q, D, V, delta, rho_Q)` persisted in SQLite and mounted into `python3 -I` jailed siblings via pure-stdlib `mount_inherited_genes_for_sibling`.
3. **`GATE` (`prime.plato.compile_observed_system` & `validate_gene_on_task`)** — Deterministic non-circular certificate check + Kirchhoff `K_eff = 0.0` Bank-2 quarantine. *Fluency or phase coherence is never accepted as truth.*
4. **`PINCER` (`prime.sandbox.SiblingFoundry`)** — Air-gapped **Zone A** creative sandbox (`python3 -I`, stripped environment, symlink-safe path jail, macOS `sandbox-exec` Seatbelt profile, `max_gen_depth = 3`, `max_active = 12`) separated strictly from **Zone B** deterministic human-approved policy execution.

---

## The Four-Repository Ecosystem (One Canonical Source per Capability)

PRIME operates as one of four focused, dependency-acyclic sister repositories:

| Programme | Canonical Domain | Repository | Public Documentation |
| :--- | :--- | :--- | :--- |
| **PRIME** *(this repo)* | Ship of Theseus self-compiling runtime, 4-layer adaptive memory, executable algebraic genes, Universal Geometry Compiler (`Phases I–XVIII`), spherical JEPA selector, Zone A `SiblingFoundry` | [`Osika-Innovation/prime`](https://github.com/Osika-Innovation/prime) | [`osika-innovation.github.io/prime`](https://osika-innovation.github.io/prime/) |
| **KIN** | Local-first Sovereign Computing Environment (Web + Tauri v2 + Bun `:47600` node, Ed25519 `kin.event/v1` log, `Ctrl+T` live moldable UI, `DolDoc` Wiki Graph) | [`Osika-Innovation/kin`](https://github.com/Osika-Innovation/kin) | [`osika-innovation.github.io/kin`](https://osika-innovation.github.io/kin/) |
| **Replicator** | Physical wave engineering & programmable matter (`Desktop Replicator Rev S / Rev F2`, CAD, `RP2350B` firmware, Metal digital twin, volumetric acoustics/optics) | [`Osika-Innovation/replicator`](https://github.com/Osika-Innovation/replicator) | [`osika-innovation.github.io/replicator`](https://osika-innovation.github.io/replicator/) |
| **Karma** | Mathematical foundations & machine-checked complexity theory (`60+` Lean 4 finite-lattice modules, `P vs NP` barrier & certificate monographs, OPH consensus theory) | [`Osika-Innovation/karma`](https://github.com/Osika-Innovation/karma) | [`osika-innovation.github.io/karma`](https://osika-innovation.github.io/karma/) |

**Acyclic Dependency Law:** `Karma (Math) -> PRIME (Intelligence) -> {KIN (Sovereign OS), Replicator (Physical Hardware)}`. PRIME never imports `kin`, `cad`, or `twin` hardware packages.

---

## Epistemic & Safety Guardrails

- **Complexity Honesty (`p_vs_np_claim = "NONE"`):** PRIME neither assumes `P != NP` nor claims `P = NP`. Amortized zero-discovery-cost gene reuse (`C_disc / (K * Q) -> 0`) and structured algebraic compression (`1.44e17x` on 64-qubit Clifford/Stabilizer circuits; `0.0%` frontier tokens on unseen Phase-2 operator compositions) are strictly distinguished from worst-case single-shot NP-hard discovery cost.
- **Verification Over Fluency (`coherence_equals_truth = false`):** Every Bank-1 gene promotion requires quantitative out-of-sample probe verification and stability certification.
- **Sandbox & Financial Isolation (`paper_only = true`):** Zone A child workers execute with zero credentials, stripped environments, and zero live order-submission authority.

---

## Documentation & Interactive Atlases

- [`docs/CLAIM_CLASSIFICATION_AND_BENCHMARKS.md`](./docs/CLAIM_CLASSIFICATION_AND_BENCHMARKS.md) — Explicit `PROVED · LEAN 4` vs. `MEASURED` vs. `MODELED` Claim Matrix & Reproducible Benchmarks
- [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) — The 4-Primitive Kernel, Executable Genes vs. RAG, and Universal Geometry Compiler
- [`docs/THEOREMS_AND_LEAN.md`](./docs/THEOREMS_AND_LEAN.md) — Machine-Checked Pure-`Init` Lean 4 Theorems (`Theorems I-X` & `Theorem VII`)
- [`docs/ECOSYSTEM_AND_INTERFACES.md`](./docs/ECOSYSTEM_AND_INTERFACES.md) — Runtime Contracts with KIN (`:47600` / `:8770`), Replicator, and Karma
- [`docs/PUBLISHING_BOUNDARIES.md`](./docs/PUBLISHING_BOUNDARIES.md) — Open-Source Release Gates, Single-Source Rules, and Zero-Leak Verification
