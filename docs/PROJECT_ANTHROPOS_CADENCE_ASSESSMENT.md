# Project Anthropos — Bernard Müller's Cadence Integration Assessment

**Status:** Source-Grounded Audit (`DOCUMENTED` · `DERIVED` · `MEASURED`) · **Target:** [`muellerberndt/cadence`](https://github.com/muellerberndt/cadence) (`v0.110.1`, GPLv3) ↔ `PRIME` (Apache-2.0)

---

## 1. Executive Verdict

**Cadence** (`muellerberndt/cadence`, `v0.110.1`) and **PRIME** descend from the same Observer Patch Holography (`OPH`) intellectual lineage, yet they solve complementary halves of the artificial-organism problem and carry **an explicit software-licensing boundary (`GPLv3` vs. `Apache-2.0`)**:

1. **What Cadence already solves better than a naive neural network:** Persistent equilibrium world models across named `Region`s (`visual_cortex`, `cortex`, `motor_cortex`, `prefrontal_cortex`), block-sparse active-range reuse during settling (`equilibrate(..., fast=True)`), strict contraction certificates (`cd.certificate`), 4 built-in memory lifetimes (`working_memory`, `history`, `recall`, `hippocampus` + opt-in `LongTermMemory` / `bound` records / `RecordHeads`), homeostatic `Arousal` (`routine` vs `aroused`), streaming speech (`speech.StreamReader`), and rigorous protocol/conformance testing (`benchmarks/system2` Hampton metamemory test).
2. **Where Cadence alone stalls or remains open:**
   - **No autonomous oscillatory Heart clock:** A strictly contractive `NeuralGraph` forgets its initial condition at a unique fixed point unless driven by an external trace or memory (`docs/settling.md`).
   - **No spatial/geometric wave transport or algebraic skill compilation:** Cadence does not compile recurring symbolic/dynamical operators into zero-shot `ExecutableGene` intertwiners (`E o T = Q o E`) or prove chart obstructions in Lean 4.
   - **System 2 advantage beyond the recall signal remains open:** In Cadence's own `benchmarks/system2` (Hampton 2001 metamemory test across 12 founders), the System 2 observer area earns `0.686` vs System 1 alone `0.617`, **but** a fixed threshold on the same recall match earns `0.684` (winning 4, tying 1, trailing 7 founders).
   - **License incompatibility for direct code copying:** `cadence-net v0.7.0` (Sep 2026) was MIT, but `muellerberndt/cadence v0.110.1` is **GPLv3**, whereas `PRIME` is **Apache-2.0**. Copying GPLv3 code into `prime/` would relicense PRIME.

**Engineering Resolution:** Implement PRIME's semantic equilibrium patch cortex natively in clean-room Apache-2.0 (`prime/anthropos/core.py` -> `EquilibriumSemanticCortex`), and define a typed interface protocol (`CadenceAdapterContract`) so an end user who installs `cadence-net` separately can bridge PRIME's `ToroidalHeart` + `MovingSeamGate` + `ExternalTruthGate` onto a `cadence.Brain` at runtime without mixing licenses.

---

## 2. Source-Grounded Anatomy of Cadence (`v0.110.1` & PatchNet Lineage)

### 2.1 Evolution from PatchNet (`TemporalPatchNet`, `RecordPatchNet`, `BeliefPatch`) to `Brain.compose`

| Historical / Current Mechanism | Observed Role & Implementation | Status in `cadence v0.110.1` |
|---|---|---|
| **`TemporalPatchNet`** | Transition-prediction patch network mapping state dynamics over time for action anticipation and disturbance protection. | Consolidated into `Brain.compose` recurrent regions + `working_memory` / `history` traces (`src/cadence/regions.py`, `src/cadence/memory.py`). |
| **`RecordPatchNet`** | Gated linear context paired with an episodic record store (`dream` / `sleep` consolidation back into slow synaptic weights). | Consolidated into `RecordHeads` (`src/cadence/record_heads.py`), `recording.py`, and `LongTermMemory` (`src/cadence/longterm.py`). |
| **`BeliefPatch`** | Assimilation of sensory expectations vs. observations, generating scalar surprise signals that toggle `habit` / `imagination` / `learning`. | Consolidated into `Arousal` (`src/cadence/arousal.py`: `routine` vs `aroused` via log-ratio `surprise` and reward `want`). |
| **`Brain` & `Connectome`** | All regions share **one** connectome (`visual_cortex`, `cortex`, `motor_cortex`, `prefrontal_cortex`) and settle jointly to a single equilibrium under `NeuronModel(dt, slope, threshold, gain, leak, adaptation)`. | Core (`src/cadence/brain.py`, `src/cadence/connectome.py`). Supports `"cpu"` (NumPy float64 + fused kernel), `"torch"` (CUDA/MPS), `"mlx"`, and WASM/WebGPU (`kernels/wasm/`, `kernels/webgpu/`). |
| **System 2 Observer (`benchmarks/system2`)** | Observing area with returning feedback settled inside the same neural equilibrium, tested on Hampton (2001) pass-for-half-pay metamemory. | Audited (`benchmarks/system2/README.md`): `0.686` pay vs `0.617` System 1, vs `0.684` fixed recall-match threshold (`S3a`/`S3c` read/return cuts fail on 4/12 founders). |
| **Streaming Speech (`speech.StreamReader`)** | 16 kHz audio -> `10 ms` `log_mel` frames (`FRAME`, `HOP`) -> `40 ms` `Hearing` window -> brain settle -> letter decoder (`Alphabet`, `WordBeam`, `collapse`). | Active (`src/cadence/speech/stream.py`, `frontend.py`, `decode.py`, `align.py`, `correct.py`). |

### 2.2 Overlap Consensus, Equilibrium Detuning & `cd.certificate`

In Cadence (`docs/settling.md`, `src/cadence/brain.py`), a brain's state `x` evolves toward a fixed point under input `drive`:
- **Fixed-point residual (`residual(drive, state)`):** Checks equation error rather than step movement `|x_t - x_{t-1}|`, because saturated neurons can stop moving while still violating their equilibrium equation.
- **Fast active-range settling (`equilibrate(..., fast=True)` + `BlockTransport` in `src/cadence/blocks.py`):** Reuses block matrix-vector products for any source population range whose activation did not change since the prior step, cutting wasted work on large sparse connectomes.
- **Contraction certificate (`cd.certificate`):** When every neuron's absolute incoming effective weight sum satisfies $\sum_j |W_{ij}^{\text{eff}}| < 1 / L$ (with $L$ the max activation slope and `Adaptation` off), one free-phase step is strictly contractive and `certificate` bounds distance to the **unique** equilibrium.
- **Adaptation (`Adaptation(tau_steps=50.0, strength=1.0)`):** Subtracts a slow fatigue trace `a` from drive (`a <- a + (s - a)/tau_steps`). Useful for oscillations/rhythm, **off by default** because it violates static fixed-point contraction.

### 2.3 State Reconciliation vs. Parameter Learning (`v0.110.0` Centred Actor)

Cadence enforces a clean timescale separation (`docs/settling.md`, `docs/life.md`, `CHANGELOG.md`):
1. **State Reconciliation (Fast):** `settle` / `equilibrate` modifies **zero weights**. It finds compatible neural activations across reciprocal regions under the current observation + active memories.
2. **Parameter Learning (Slow, Contrastive Two-Phase + Centred Three-Factor RL):**
   - Supervised `lesson` updates change synapses from the difference between a free settle and a nudged settle (`EqProp`).
   - Continuing RL (`Brain.live`) uses `ActorCritic` (`v0.110.0` centred step: subtracts usual activity share from eligibility, lets biases absorb mean drift, normalizes `eta * dopamine * g / (1 + |g|^2)` with `dopamine_cap = 10`).
   - `Arousal` gates plasticity (`surprise = log(error / (tolerance * usual + floor * scale))`, `want`, `heat` sampling temperature widening) so a calm brain (`routine`) protects acquired skills against drift on uninformative moments.

---

## 3. Computational Cost of Settling & Compatibility Matrix

| Dimension | Cadence (`v0.110.1`) | PRIME (`prime.anthropos` / `prime`) | Integration Verdict |
|---|---|---|---|
| **Core Dynamical Law** | Contractive equilibrium settling across reciprocal `Connectome` regions (`q < 1`). | Counter-rotating oscillatory wave SSM (`ToroidalHeart`) + algebraic intertwiners (`E o T = Q o E`). | **Complementary:** Oscillations carry phase/velocity across sensory blackouts (`0.373` vs `0.462` RMSE in `exp2`); contractive patches resolve static multi-constraint beliefs. |
| **Computational Cost of Settling** | `O(sweeps * active_blocks)`. Even with `fast=True` block reuse, settling **every** region on every frame scales poorly if `K` grows and all regions wake (`13.14x` CPU time `K=8 -> 128` in `exp1` Arm B). | `MovingSeamGate` wakes *only* patches whose change `||u_p(t) - u_p(t-1)||` or strain crosses Heart-modulated vigilance (`1.555x` updates `K=8 -> 128`, **`13.8x` fewer updates at `K=128`**). | **PRIME improves Cadence's scaling:** External Moving Seam + Heart arousal cuts large-model settling work (`T8_change_proportional_work_bound` proven in Lean 4). |
| **Oscillatory Continuity** | `Adaptation` generates rhythms but breaks `cd.certificate`; unique fixed point erases history without external traces. | `ToroidalHeart` maintains persistent multi-scale phase `T^M` with zero-work skew-symmetric `J = -J^T` (`T1`) and coupled small-gain stability (`T3`). | **Separate Substrates, Small-Gain Coupled:** Never mix oscillatory `Adaptation` inside the contractive cortex; couple Heart and Cortex across a bounded seam (`lhs < rhs` certified). |
| **Semantic World Model** | Rich associative/episodic `RecordHeads`, `LongTermMemory`, bound multimodal records, and `Brain.live` arousal. | Pure `prime.anthropos.EquilibriumSemanticCortex` (clean-room Apache-2.0) + `ExecutableGene` Bank 1. | **Cadence-style semantic cortex fills PRIME's gap** between low-level continuous waves and symbolic `ExecutableGene` synthesis. |
| **Truth vs. Coherence** | Checks equation residual (`residual <= tolerance`) + behavioral task score (`Brain.live` reward). | Explicit `ExternalTruthGate` quarantining silent false equilibria (`exp5`: `50/50` caught, ECE `0.50 -> 0.025`; Lean `T4`). | **Mandatory PRIME Guardrail:** Both systems require external truth grounding (`coherence_equals_truth = False`). |
| **Software License** | **GPLv3** (`v0.110.1`) | **Apache-2.0** | **Strict Boundary:** Zero GPLv3 code in `prime/`. Interface strictly via `CadenceAdapterContract` protocol. |

---

## 4. Explicit Mathematical & Software Interface (`CadenceAdapterContract`)

In `prime/anthropos/core.py`, PRIME defines the exact seam separating PRIME's autonomous Heart/Observer/Gate from any Cadence-compatible equilibrium cortex:

```python
class CadenceAdapterContract(Protocol):
    def settle_patches(
        self,
        boundary_drive: np.ndarray,   # shape (K, d_p) from TwelvePortObserver + Heart phase bias
        active_mask: np.ndarray,      # boolean (K,) from MovingSeamGate (1-hop neighborhood expanded)
        max_sweeps: int,              # compute budget allocated by ToroidalHeart arousal
    ) -> Tuple[np.ndarray, int, int, float, bool]:
        """Returns (beliefs, sweeps_used, active_patch_updates, overlap_strain, converged)."""
        ...

    def certify_contraction(self) -> Tuple[bool, float]:
        """Returns (certified, q_mind) with q_mind < 1.0 required for small-gain coupling."""
        ...
```

### Explicit Mathematical Coupling Equations
Let `m_t = (psi_+, psi_-)` be PRIME's persistent `ToroidalHeart` state with radial retention $d_h \in (0, 1)$, and let `x_t` be the semantic patch cortex state with certified contraction factor $q_m < 1$:

1. **Observer -> Seam Drive:** $u_p(t) = \Pi_p(y_t, \hat{y}_t) + \epsilon_{\text{heart}} \operatorname{Re}(\psi_{+, p \bmod M}(t))$, where $\|\epsilon_{\text{heart}}\| \le \gamma_{hm}$ is strictly bounded.
2. **Moving Seam Vigilance Gate:** Patch $p$ enters `active_mask` iff $\|u_p(t) - u_p(t-1)\|_2 + 0.75\,\text{strain}_p(t) + \text{arousal\_cursor}_p(t) \ge \tau_v$.
3. **Coupled Small-Gain Certificate (`T3`):** Closed-loop stability is guaranteed whenever $\gamma_{hm}\gamma_{mh} < (1 - d_h)(1 - q_m)$ (measured in `anthropos_benchmark_receipt.json`: `0.0088 < 0.021336`, `q_mind = 0.644404`).
4. **Cortex -> Gate -> Heart:** Settled predictions pass through `ExternalTruthGate` (`coherence_equals_truth = False`). Verified episodes enter grounded `sleep()` replay; false equilibria trigger quarantine without mutating slow cortex weights.

---

## 5. Empirical Summary: Where PRIME Helps Cadence & Where Cadence Helps PRIME

From `docs/receipts/anthropos_benchmark_receipt.json` (`science_sha256 = 53ce923d...0df3`):
- **Where PRIME's Moving Seam & Heart help an Equilibrium Cortex (`exp1`):** When world-model size grows `16x` (`K = 8 -> 128`) under localized change (`2` patches/step), full-cortex settling (`Arm B`) grows `16.223x` in updates (`13.14x` CPU time), whereas Heart + Moving Seam (`Arm D`) grows only **`1.555x` in updates (`2.423x` CPU time)** — an order-of-magnitude reduction in wasted settling work, beating even a matched conventional EMA scheduler (`Arm E`: `2.329x` updates / `3.387x` CPU time).
- **Where Contractive Cortices Still Struggle (`exp2`, honest negative):** Purely contractive patch settling (`Arm B` `0.46234`, `Arm D` `0.4802` blackout RMSE) underperforms a pure counter-rotating wave SSM (`Arm C` `0.37298` blackout RMSE) during prolonged `30%` sensory blackouts unless oscillatory phase velocity directly drives the readout during blackout.
- **Where Cadence-style Semantic Cortices & Sleep Beat Pure Waves (`exp4` & `exp7`):** Grounded episodic replay during sleep recovers distractor-damaged associative recall (`0.28941 -> 0.27481`, `+0.0146` gain vs `0.0` without grounded replay) while preserving persistent structure over `2,000` continuous steps (`max_belief_norm = 2.7725`, zero NaN/Inf).
