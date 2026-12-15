# PRIME Architecture — Four Primitives and Executable Genes

**Status:** Canonical v0.1 (`DERIVED` · `MEASURED`) · **Package:** `prime` (`< 6,000` LOC active core)

---

## 1. Why Prose RAG Fails Cumulative Intelligence

Standard agentic memory architectures store raw trajectories or natural-language summaries in a vector database (RAG). On exact task repeats, prose retrieval reduces prompt length; however, on **unseen compositions of previously solved dynamics** (`Q_2 o Q_1`, direct sums `g_1 + g_2`, horizon powers `Q^t`, or cross-sibling handoffs), prose memory cannot execute or compose algebraically.

In PRIME's controlled 48-task cumulative benchmark:

| Architecture | Phase-1 Discovery Frontier Dependence | Phase-2 Unseen Compositions (`12` tasks) | Phase-3 Jailed Sibling Transfer (`12` tasks) | Total External Tokens | Full-Cost Sibling Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stateless Frontier** | `100.0%` | `100.0%` | `100.0%` | `43,200` | `1.00x` |
| **Steelmanned Prose RAG** | `70.0%` | `100.0%` | `100.0%` | `44,200` | `0.98x` |
| **PRIME (`ExecutableGene` + `SphericalGeneJEPA`)** | `33.3%` | **`0.0%`** | **`8.33%`** | **`7,200` (`-83.3%`)** | **`13.45x`** |

---

## 2. The Four Irreducible Primitives

### 2.1 `PATCH` — Bounded Observation Screen (`prime.genes.TaskProbeCache`)
Instead of repeatedly querying an expensive simulator or external model for every candidate hypothesis, `build_task_probe_cache` evaluates a minimal probe basis once (`3` probes for rank-certified low-dimensional families) and caches input-output pairs `(X_probe, Y_probe, f_probe)` together with invariance signatures.

### 2.2 `GENE` — Validity-Guarded Intertwiner (`prime.genes.ExecutableGene`)
An `ExecutableGene` is a content-addressed algebraic tuple `(E, Q, D, V, delta, rho_Q)`:

- **Encoder `E: R^N -> R^r`** (`r << N`) projecting ambient observations onto an invariant subspace.
- **Reduced Operator `Q: R^r -> R^r`** advancing the latent state (`E(T(x)) = Q(E(x)) + Delta`).
- **Decoder `D: R^r -> R^m`** reconstructing only the task-relevant observable `f(x) = D(E(x))`.
- **Validity Contract `V`** specifying exact domain invariants, conditioning ceiling `kappa_bits`, and probe residual tolerance `delta`.
- **Compositional Closure:** Two verified genes compose directly in latent space via `compose_sequential_genes` (`Q_2 @ Q_1` when adapters match) and `compose_direct_sum_genes` (`block_diag(Q_1, Q_2)`), yielding zero-shot execution on composite tasks without re-invoking frontier search.

### 2.3 `GATE` — Non-Circular Verification & Bank-1 / Bank-2 Split
PRIME separates memory into two append-only banks inside `ExecutableGeneStore`:

- **Bank 1 (Verified Executable Laws):** Admitted *only* when out-of-sample probe error, spectral stability `rho_Q`, and conditioning bounds pass deterministic checks.
- **Bank 2 (Certified Obstruction Walls):** When `compile_observed_system` (`prime.plato.geometry_compiler`) detects non-Clifford magic proliferation, bulk Hénon/percolation chaos (`h_int >= 0.70`), or `C-INT1` regular-graph indistinguishability (`Chvatal` vs. `Bipartite4Reg12`), PRIME stores the spherical obstruction cone in `SphericalGeneJEPA` and sets Kirchhoff conductance `K_eff = 0.0` in `< 1 ms`.

### 2.4 `PINCER` — Air-Gapped Zone A `SiblingFoundry` (`prime.sandbox.SiblingFoundry`)
Recursive self-improvement occurs exclusively inside **Zone A**:

- Isolated child workspaces under `python3 -I` (isolated mode), sanitized environment variables (`0` API keys or Keychain handles), symlink-escape prevention, and macOS `sandbox-exec` Seatbelt profiles (`build_seatbelt_profile`).
- Hard recursion limits: `MAX_GENERATION_DEPTH = 3`, `MAX_ACTIVE_SIBLINGS = 12`, and per-sibling Kondo compute budgets.
- `mount_inherited_genes_for_sibling` exports verified Bank-1 genes into a pure-Python-stdlib runtime module inside the child's workspace, so jailed siblings execute inherited representations with zero third-party package dependencies.
- Siblings never mutate Bank 1 directly; they emit cryptographically hashed `PROMOTION_PROPOSAL` packets that must clear `GATE` and independent review.

---

## 3. Repository Layout

```text
prime/
├── prime/
│   ├── genes/
│   │   ├── quantum_resonator_compression.py   # Observable intertwining (Theorem VII)
│   │   ├── genesis_dna_runtime.py             # Content-addressed DNA registry & integrity checks
│   │   └── executable_gene_kernel.py          # ExecutableGene, SphericalGeneJEPA, Kernel & stdlib bridge
│   ├── plato/
│   │   └── geometry_compiler.py               # Universal Geometry Compiler (Theorem X, blind chart synthesis)
│   ├── sandbox/
│   │   └── sibling_foundry.py                 # Zone A python3 -I jail, Kirchhoff K_eff=0 & Seatbelt profiles
│   └── minimal/
│       └── genome.py                          # Minimal assumption-tracked EpistemicGenome
├── lean/                                      # 12 pure-Init Lean 4 modules (Theorems I-X, 0 sorry)
├── docs/                                      # Canonical single-source Markdown documentation
├── site/                                      # Static GitHub Pages template, catalog & theme assets
├── tools/                                     # build_site.py, audit_public.py, hub_bridge.py
└── tests/                                     # Standalone unit & integration verification suite
```
