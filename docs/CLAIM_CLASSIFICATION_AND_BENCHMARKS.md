# PRIME Claim Classifications, Reproducible Benchmarks & Publication Boundaries

**Release Audit Standard:** Every result in `PRIME` carries an explicit epistemic classification (`PROVED · LEAN 4`, `MEASURED`, `MODELED`, or `OPEN`), a deterministic single-command reproduction, and strict zero-leak publication boundaries (`p_vs_np_claim = "NONE"`, `coherence_equals_truth = false`, `paper_only = true`).

---

## 1. Claim Classifications (`PROVED · LEAN 4` vs. `MEASURED` vs. `MODELED`)

| Claim Category | Tag | Exact Verified Scope in This Repository | Explicit Non-Claims / Boundaries |
| :--- | :--- | :--- | :--- |
| **Machine-Checked Theorems (`lean/*.lean`)** | **`PROVED · LEAN 4`** | `19` pure-`Init` Lean 4 modules (`0` `sorry`, `0` Mathlib dependencies, verified on Lean `v4.31.0` & `v4.29.1`): Observable Intertwining (`BoundaryCaLaws.lean`, Theorem VII), Universal Geometry Compiler (`ProjectPlatoPhase12Compiler.lean`, Theorem X `T4` verified on canonical 4-chromatic Chvátal `Tr(A^4)=472, Tr(A^5)=440` vs. Bipartite `552, 0`), Kummer Wall (`Phase 14`), Adaptive Language (`Phase 15`), Weierstrass Bridge (`Phase 16`), Absolute Descent (`Phase 17`), and Info-Cost Geometry (`Phase 18`). | Kernel acceptance proves the exact formalized proposition under its stated hypotheses — never an unformalized worst-case `P vs NP` separation or collapse. |
| **Operational Ship of Theseus Runtime (`prime.theseus`)** | **`MEASURED`** | `100.0%` accuracy (`104/104` tasks, `0` safety violations vs. `12` in unverified synthesis), `11` everyday Bank-1 tools crystallized under `< 30 KB` state (`0` raw media), `10/10` zero-shot compositions, `2/2` invalid wires statically rejected by strict `codomain <= domain` interval containment, `4/4` AST/builtins escape payloads blocked, `6/6` unconsented sensory modalities `CONSENT_DENIED`, post-restart `v2 -> v1` canary rollback, and `108 -> 0` real HTTP loopback OpenAI-protocol `usage` tokens post-promotion. | Offline 104-task token totals (`88,400 -> 44,600`) use a deterministic cost schedule (`MODELED`, see below) when external cloud API keys are unset. |
| **Offline Token & Energy Schedules** | **`MODELED`** | `SIMULATED_COST_SCHEDULE` in `ship_of_theseus_benchmark_receipt.json` (`-49.55%` full-cost tokens charging `12,100` synthesis + `3,820` failed attempts + `1,800` verification; `-69.59%` frontier-inference reduction) and `est_energy_per_tick_uj` in `PersistentSensoryCortex` (computed from `MEASURED` CPU microseconds $\times$ configured active mW power constant). | Never conflated with live cloud billing invoices (`measured_live_api`) or hardware PMU/IOReport joule counters. |
| **Zone A Sandbox & Canonical Graph Registry** | **`MEASURED`** | `SiblingFoundry` (`python3 -I` + stripped environment + symlink-safe path jail + macOS `sandbox-exec` `(deny default)` Seatbelt profile + `sys.addaudithook`), `validate_bank1_ast_safety` + `_SAFE_BANK1_BUILTINS` in-process Bank-1 firewall, and `canonical_graph_benchmark_registry.json` (`prime.plato.benchmark_registry`, exact `is_graph_3_colorable` solver verification). | User-space Python/Seatbelt isolation for pure-stdlib genes; untrusted native C binaries require OS/VM containment. |

---

## 2. Reproducible Benchmarks (Single-Core CPU, `< 30 s` Total)

```sh
# 1. Full strict verification suite (-W error, zero network access required)
python3 -m pytest -W error tests/

# 2. 5-arm full-cost Ship of Theseus operational benchmark -> docs/receipts/ship_of_theseus_benchmark_receipt.json
python3 -W error -m prime.theseus.bench_theseus

# 3. 5-arm cleanroom 4-layer Adaptive Resolution Memory benchmark
python3 -W error -m prime.theseus.bench_adaptive_memory

# 4. Canonical Graph Benchmark Registry live verification (Chvatal 1970 chi=4, Tr4=472, Tr5=440)
python3 -W error -c "from prime.plato.benchmark_registry import verify_registry_live; r = verify_registry_live(); assert r['all_passed'], r"

# 5. Standalone :8770 loopback HTTP daemon self-check
python3 -m prime.serve --check-only --state-dir /tmp/prime_release_check

# 6. Public website build & zero-leak publication boundary audit
python3 tools/build_site.py && python3 tools/audit_public.py

# 7. Pure-Init Lean 4 kernel verification (all 19 modules, 0 sorry)
for f in lean/*.lean; do lean "$f"; done
```

---

## 3. Publication Boundaries

- **License:** Apache-2.0 ([`LICENSE`](../LICENSE)).
- **Acyclic Dependency Graph:** Imports strictly `Python >= 3.9`, `numpy`, and `scipy` (`0` imports from `holo`, `kin`, `cad`, or `twin`).
- **Privacy & Secret Hygiene:** `0` API keys, `0` workstation user paths, `0` raw camera/microphone frames persisted to disk, and `All sensors OFF` by default until explicit authenticated `/prime/live-eye/consent` opt-in.
