# PROJECT ANTHROPOS: The Computational Anatomy of PRIME
## From Artificial Intelligence to Artificial Organism

**Epistemic Contract:** `p_vs_np_claim = "NONE"` · `coherence_equals_truth = False` · `biological_inspiration_implies_complexity_breakthrough = False`  
**Verified Artifacts:** [`prime/anthropos/`](../prime/anthropos/) · [`lean/ProjectAnthroposInvariants.lean`](../lean/ProjectAnthroposInvariants.lean) · [`docs/receipts/anthropos_geometry_receipt.json`](receipts/anthropos_geometry_receipt.json) · [`docs/receipts/anthropos_benchmark_receipt.json`](receipts/anthropos_benchmark_receipt.json) · [`docs/receipts/anthropos_plato_key_audio_receipt.json`](receipts/anthropos_plato_key_audio_receipt.json)

---

## 1. Deep Architectural Archaeology of PRIME

Project Anthropos does **not** discard PRIME's existing four-pillar architecture (`Pillar 01 Observer · Pillar 02 Pincer · Pillar 03 Gate · Pillar 04 Compiler`). Instead, it audits every existing mechanism across `prime/` to separate what already exists, what is redundant, what is complementary, and what was genuinely missing.

| Existing PRIME Mechanism | Module(s) | Classification | Findings & Role in Anthropos |
| :--- | :--- | :--- | :--- |
| **Dual-Torus Cracked-Seam SSM & Two-Clock Moving Observer** | `prime/ssm/cracked_seam_ssm.py`, `prime/observer/moving_observer.py` | **Exists (Overloaded)** | Previously asked to perform *both* autonomic persistence and high-dimensional semantic memory. In Anthropos, this becomes the **Toroidal Heart & Autonomic Clock**, freed from storing all world facts directly. |
| **5-Layer Topological Observer & FERN** | `prime/observer/topological_observer.py`, `lean/BoundaryCaLaws.lean` | **Exists & Complementary** | Supplies exact Hodge cohomology (`B1*B2 = 0`), `SU(2)` path holonomy, Čech 2-cocycle gluing, Kirchhoff dead-core `K_eff = 0`, and RMSNorm FERN anchoring. |
| **Learned Temporal Pincer (`INTACT` + `SADL`)** | `prime/theseus/temporal_pincer.py` | **Exists & Complementary** | Couples causal forward prediction `F_phi` with goal-conditioned action `G_eta` and demand-supply monitoring, matching cerebellum/basal-ganglia motor prediction. |
| **Universal Geometry Compiler (`Project Plato I–XVIII`) & `ExecutableGene`** | `prime/plato/geometry_compiler.py`, `prime/genes/executable_gene_kernel.py` | **Exists (Pillar 04 Core)** | Compiles recurring laws into verified intertwiners `E o T = Q o E` (Bank 1) and seals incompressible obstructions (Bank 2). |
| **Ship of Theseus & Zone A `SiblingFoundry`** | `prime/theseus/runtime.py`, `prime/sandbox/sibling_foundry.py` | **Exists (Pillar 03 Gate)** | Enforces `GATE`, `GeneProvenance`, `python3 -I` sandbox compilation, and `0`-token Bank-1 skill reuse. |
| **Adaptive Resolution Memory & `FastSeamsMemory`** | `prime/theseus/adaptive_memory.py`, `prime/observer/moving_observer.py` | **Complementary / Partially Overlapping** | `FastSeamsMemory` provides O(1)-KV outer-product recall; `AdaptiveResolutionMemory` provides 4-tier Ward/RNS storage. Missing a **local contractive semantic belief graph**. |
| **Minimal Organism (`FEEL/MOVE/REMAP`) & `Morphogenesis`** | `prime/observer/minimal_organism.py`, `prime/observer/morphogenesis.py` | **Complementary Sibling Lines** | Smooth algebraic diffeomorphism remapping (`SmoothDiffeoChart`) and discrete CNF `5/7` frustration morphogenesis. |
| **Contractive Semantic Equilibrium Cortex + Grounded Sleep** | *Previously missing in `prime/`* | **Genuinely Missing -> Built (`prime/anthropos/core.py`)** | Clean-room Apache-2.0 Cadence-style patch graph (`EquilibriumSemanticCortex`) with local repair, slow contrastive learning, episodic surprise records, and grounded sleep replay. |
| **Coupled Heart–Mind Small-Gain Certification & Streaming Barge-In Voice** | *Previously partial* | **Genuinely Missing -> Built (`core.py`, `voice_plato_lab.py`)** | Explicit small-gain proof (`T3`), change-proportional `MovingSeamGate` (`T8`), and `< 40 ms` interruptible streaming voice with chiral echo subtraction. |

---

## 2. Reverse-Engineering the Human Organism from First Principles

Rather than a superficial 1-to-1 organ-to-module mapping, we ask what **computational problem** each biological subsystem solves, its **timescales**, **information interfaces**, and the **minimal mathematical abstraction** needed to reproduce its function.

| Biological Structure | Computational Problem Solved | Characteristic Timescales | Information Interfaces | Minimal Mathematical Abstraction |
| :--- | :--- | :--- | :--- | :--- |
| **Heart & Intrinsic Cardiac NS (`ICNS`)** | Maintains unbroken autonomous temporal carrier, metabolic/compute energy budget, and local reflex stability without cortical micromanagement. | `0.2–1.5 s` beat cycle; `50–200 ms` beat-to-beat HRV modulation | Bidirectional vagal + baroreceptor/mechanical strain afferents; hormonal/autonomic efferents | Counter-rotating bounded oscillatory bank $(\psi_+, \psi_-)$ with zero-work skew coupling $J=-J^\top$ (`T1`) and radial ISS damping $d_h \in (0, 1)$. |
| **Vagus Nerve & Autonomic NS (`ANS`)** | Low-bandwidth bidirectional interoceptive telemetry (~80% afferent visceral status, ~20% efferent pacing) balancing readiness vs. rest. | `10 ms–10 s` | Visceral sensors $\leftrightarrow$ brainstem solitary nucleus $\leftrightarrow$ cardiac/organ effectors | Compact 7-signal interoceptive vector + scalar `arousal` gating learning rate, exploration temperature, and seam vigilance. |
| **Brainstem & Reticular Activating System (`RAS`)** | Global state transitions (deep sleep / quiet routine / aroused alertness) and survival interlocks below conscious deliberation. | `1–50 ms` reflexes; `100 ms–min` arousal shifts | Ascending neuromodulatory projections; descending spinal/motor gates | Non-overridable Tier-3 hardware/reflex interlocks + `arousal_level` threshold switching `routine` vs `aroused` modes. |
| **Thalamus & Thalamocortical Loops** | Dynamic sensory-and-attention router: gates what reaches cortex (`TRN` inhibition) and coordinates inter-regional phase synchrony. | `5–40 ms` burst/tonic switching; `10–100 Hz` oscillations | Sensory periphery $\to$ relay nuclei $\to$ cortex; Layer-6 corticothalamic feedback | `MovingSeamGate`: activates patch subset $\mathcal{A}_t$ only where change + strain + Heart phase crosses vigilance $\tau_v$, scaling work as $O(c(D+1))$. |
| **Cerebral Cortex** | Massive parallel constraint satisfaction over structured world beliefs via bidirectional hierarchical prediction and local repair. | `20–200 ms` local settling; `hours–years` synaptic consolidation | Thalamocortical sensory drives; sparse inter-areal callosal/association overlaps | Contractive reciprocal patch graph $x_p \leftarrow (1-\alpha)x_p + \alpha\tanh(u_p + \sum_q W_{pq}x_q)$ with $q_m < 1$ (`T2`) + local two-phase learning. |
| **Hippocampus & Entorhinal Grid Cells** | Rapid one-shot episodic binding without overwriting slow cortical weights, plus metric/phase-code spatial indexing (`RNS` / toroidal grid modules). | `100–250 ms` theta cycles; `50–150 ms` sharp-wave ripples during sleep | Entorhinal cortex $\leftrightarrow$ dentate/CA3/CA1 $\leftrightarrow$ neocortical replay | Multi-modulus toroidal address space + sparse `episodic_records` prioritized by surprise & `GATE`-verified truth for offline replay. |
| **Basal Ganglia** | Action selection, credit assignment across delayed outcomes (`TD` dopamine error), and disinhibition of competing motor programs. | `50–500 ms` gating; `seconds` eligibility traces | Corticostriatal states $\to$ striatum/GPi $\to$ thalamic motor disinhibition | Centred three-factor actor-critic (`surprise` + `want` reward-drop signal + eligibility trace) + `SADL` / `INTACT` action gating. |
| **Cerebellum** | Fast, feedforward internal forward models predicting sensory consequences of motor commands and timing precision errors. | `5–50 ms` | Pontine mossy fibers (efference copy) + inferior olive climbing-fiber errors | Fast local predictor `F_phi` cancelling self-generated sensory echo (`177 dB` chiral audio subtraction in `voice_plato_lab.py`). |
| **Glia & Neuromodulators** | Slow metabolic support, homeostatic gain scaling, synaptic pruning/shielding (myelination), and global mode broadcast (`NE`, `ACh`, `DA`, `5-HT`). | `seconds–hours` | Extrasynaptic volume transmission & astrocytic metabolic wrap | Myelination importance shielding $1/(1+\lambda I_p)$, arousal broadcast scalars, and dormant synapse pruning. |
| **Sensory & Motor NS** | Band-limited, pose-invariant transduction at the body boundary (`retinotopy`, `tonotopy`, `proprioception`) + motor execution. | `1–20 ms` | External environment $\leftrightarrow$ receptor/effector boundary | `TwelvePortObserver`: tight-frame spherical boundary on $S^2$ (`cond = 1.0`, 5-design) + streaming filterbank codecs. |
| **Sleep, Dreaming & Consolidation** | Transfers verified episodic fragments into compact cortical representations while renormalizing synaptic gain and clearing unstable noise. | `minutes–hours` offline | Hippocampal SWRs $\to$ neocortex; damped external sensory input | Grounded `sleep_consolidate()`: replays **only** `GATE`-verified records into slow weights, downscaling unverified drift. |
| **Interoception, Homeostasis & Allostasis** | Predictive regulation of internal margins *before* failure (`allostasis`), separating internal viability from external reward. | `100 ms–hours` | Autonomic & somatic sensors $\to$ insular/allostatic controller | Coupled small-gain margin + `ExternalTruthGate` + predictive constraint bounds (`INS-52`). |

### Synthesis: Minimal Five-Organ Computational Organism
Reducing all 12 biological systems without redundancy yields **5 irreducible computational organs** (mapped cleanly onto PRIME's 4 pillars):
1. **Boundary Observer (`TwelvePortObserver`, Pillar 01):** Band-limited tight-frame transducers + self-echo cancellation.
2. **Autonomic Heart (`ToroidalHeart`, Pillar 01):** Persistent counter-rotating oscillatory phase clock + endogenous arousal & resource budget.
3. **Selective Seam (`MovingSeamGate`, Pillar 01/02):** Change-and-strain-triggered thalamic spotlight waking only changed neighborhoods.
4. **Semantic Cortex & Memory (`EquilibriumSemanticCortex`, Pillar 02/04):** Contractive reciprocal patch world model + grounded episodic sleep + compiled `ExecutableGene` Bank 1.
5. **External Truth Gate (`ExternalTruthGate` + `SiblingFoundry`, Pillar 03):** Non-circular verifier enforcing `coherence_equals_truth = False` and Bank-2 quarantine.

---

## 3. Steelmanned Evaluation of Competing Theories of Cognition

Every candidate theory is separated into four strict epistemic categories: `ESTABLISHED_BIOLOGY`, `DISPUTED_INTERPRETATION`, `SPECULATIVE_PHYSICS`, and `ENGINEERING_MECHANISM`.

| Theory | Core Insight | Epistemic Separation | Testable Computational Hypothesis & Empirical Verdict |
| :--- | :--- | :--- | :--- |
| **1. Pribram — Holonomic Brain Theory** | Distributed interference/spectral transforms in dendritic webs give associative recall & graceful degradation. | `ESTABLISHED_BIOLOGY`: spatial-frequency tuning in visual cortex. `DISPUTED`: literal tissue-scale optical holography. `ENGINEERING_MECHANISM`: phase-amplitude distributed coding. | **Hypothesis:** Complex phase-amplitude coding stores overlapping patterns without catastrophic crosstalk. **Status:** Supported in `DualTorusCrackedSeamSSM` (`0.373` blackout RMSE) and `holo-eq/0.2`. |
| **2. Walter Freeman — Nonlinear Neurodynamics** | Mesoscopic EEG forms rapid chaotic/itinerant transitions across attractor wings upon odor recognition, resetting with respiration. | `ESTABLISHED_BIOLOGY`: spatially patterned gamma bursts & phase cones in olfactory bulb. `DISPUTED`: role of high-dim chaos vs limit cycles. | **Hypothesis:** Non-freezing oscillatory carrier + arousal-driven saddle escape breaks false local equilibria. **Status:** Implemented via `Two-Cat` J-involution (`T6`) and Heart arousal (`exp3`). |
| **3. David Bohm — Implicate Order** | Whole-to-part folding/unfolding via nonlocal algebraic transforms (`holomovement`), inspiring boundary-bulk correspondence. | `SPECULATIVE_PHYSICS`: ontological pilot-wave/implicate cosmology. `ENGINEERING_MECHANISM`: spectral/intertwining transforms (`E o T = Q o E`). | **Hypothesis:** Global structure can be folded into compact frequency/spectral descriptors and unfolded on local patches. **Status:** Operationalized cleanly as exact `ExecutableGene` intertwiners (`T7`). |
| **4. György Buzsáki — Oscillatory Brain** | Log-spaced nested rhythms (theta/gamma/SWRs) organize neural syntax, time compression, and offline hippocampal replay. | `ESTABLISHED_BIOLOGY`: cross-frequency coupling, theta sequences, SWR memory replay. | **Hypothesis:** Log-spaced/golden-angle oscillators + grounded SWR replay outperform ungrounded equilibrium nets on blackout & retention. **Status:** **Mixed/Honest:** Replay gains `+0.0146` (`exp4`); oscillatory readout wins blackout (`0.373`, `exp2`), while rational vs golden spacing often ties when spectral coverage matches (`ONE_BRAIN_SPEC §4.12`). |
| **5. Pascal Fries — Communication Through Coherence (`CTC`)** | Effective inter-areal routing occurs when sending and receiving ensembles align excitability phase windows, avoiding dense all-to-all wiring. | `ESTABLISHED_BIOLOGY`: phase-locked gamma coherence modulates spike efficacy. `DISPUTED`: causal direction (driver vs consequence of spiking). | **Hypothesis:** Phase-weighted seam gating reduces active patch updates as world size $K$ scales. **Status:** **Supported** in `exp1` (`1.555x` updates at `K=128` vs `16.223x` full-cortex Arm B). |
| **6. Karl Friston — Predictive Processing & Active Inference** | Organisms minimize variational free energy (prediction error + complexity) via perception and action (active probing). | `ESTABLISHED_BIOLOGY`: top-down predictions & error signals. `DISPUTED`: universal single-scalar FEP reductionism. | **Hypothesis:** Minimizing prediction error *alone* fails under adversarial self-consistent corruption. **Status:** **Confirmed falsifier** in `exp5` (`50/100` silent false equilibria without `GATE`). |
| **7. Stephen Grossberg — Adaptive Resonance Theory (`ART`)** | Solves the stability–plasticity dilemma via top-down/bottom-up resonance and a **vigilance** parameter resetting mismatched categories. | `ESTABLISHED_BIOLOGY`: attentional gain & mismatch reset loops. `ENGINEERING_MECHANISM`: vigilance-gated local updates. | **Hypothesis:** Vigilance-threshold seam opening preserves old associations while isolating novel updates. **Status:** Directly instantiated in `MovingSeamGate.vigilance` + myelination shielding (`core.py`). |
| **8. Global Workspace (`GWT`) & Recurrent Processing (`RPT`)** | Massively parallel specialist processors share a capacity-limited bottleneck workspace broadcast globally on unresolved conflict. | `ESTABLISHED_BIOLOGY`: late ignition correlates with reportability. `DISPUTED`: whether ignition is sufficiency condition for consciousness. | **Hypothesis:** Parallel background waves/patches emit onto a narrow sequential workspace *only* when Čech cocycle obstruction or vigilance fires. **Status:** Supported in `TopologicalObserver` Layer 3 & `MovingSeamGate`. |
| **9. EM Field Theories (McFadden / Pockett)** | Endogenous extracellular fields provide fast, spatially integrated feedback across local microcircuits. | `SPECULATIVE_PHYSICS` / `DISPUTED`: causal sufficiency of weak ephaptic fields for conscious unity vs epiphenomenal correlate. | **Hypothesis:** A shared low-dimensional global field scalar (`arousal` / mean-field phase order) coordinates local patches at $O(1)$ wire cost. **Status:** Useful *engineering abstraction* as broadcast Heart arousal, with zero mystical EM claims. |
| **10. Penrose–Hameroff Orch-OR** | Microtubule quantum coherence and objective reduction supply non-computable insight. | `SPECULATIVE_PHYSICS`: warm wet brain microtubule coherence times lack empirical consensus (`Tegmark` decoherence bounds). | **Engineering Translation (Strict Fence):** Non-quantum-mystical translation = discrete/topological phase-locking + `GATE` abstention on uncomputable/chaotic walls (`Bank 2`). Zero quantum-mind claims in PRIME. |
| **11. Michael Levin — Bioelectricity & Morphogenesis** | Gap-junction networks store anatomical setpoints (pattern memory) and remap via error minimization (`FEEL/MOVE/REMAP`, `arXiv:2601.14096v2`). | `ESTABLISHED_BIOLOGY`: bioelectric ion-channel patterns govern regeneration/morphogenesis in planaria & Xenopus. | **Hypothesis:** Error-driven coordinate remapping + gap-junction coupling heals damaged belief manifolds. **Status:** Instantiated in `SmoothDiffeoChart` (`minimal_organism.py`), `Morphogenesis` (`morphogenesis.py`), and `EquilibriumSemanticCortex`. |
| **12. Continuous Attractor Networks (`CAN`), Grid Cells & Topological Coding** | Low-dimensional ring/torus manifolds encode heading, position, and modular RNS residue codes (`Z/pZ` grid modules). | `ESTABLISHED_BIOLOGY`: fly `E-PG` ring attractor, mammalian entorhinal grid cells. | **Hypothesis:** Toroidal RNS/phase coordinates pack exponentially large unambiguous state capacity in compact state bytes (`< 9 KB`). **Status:** Proven & measured in `GridCellRNSAddressBook` and `ProjectPlatoPhase10IcosianE8.lean`. |

---

## 4. The Heart–Mind Hypothesis & Mathematical Anatomy of Thought

### 4.1 Competing Substrate Hypotheses
We tested three explicit hypotheses for how Heart (`m_t`) and Mind (`x_t`) should relate:
- **H_A (Single Contractive Substrate — Pure Cadence):** One contractive patch graph handles everything. *Falsified on blackout continuity* (`0.462` RMSE vs `0.373` pure wave `Arm C`) and scaling (`16.2x` updates at `K=128`).
- **H_B (Pure Wave SSM — Legacy Torus Only):** Counter-rotating waves store all world structure. *Falsified on associative episodic recall and local constraint satisfaction* (lacks modular patch isolation and grounded sleep replay).
- **H_C (Separate-Timescale Coupled Substrates — Anthropos Synthesis):** Persistent counter-rotating `ToroidalHeart` (`d_h < 1`, zero-work `J`) coupled via bounded small-gain seam (`gamma_hm * gamma_mh < (1 - d_h)(1 - q_m)`, Lean `T3`) to a contractive `EquilibriumSemanticCortex` (`q_m < 1`, Lean `T2`). **Supported** for scaling (`1.555x` updates `K=8->128`), stability (`2,000` steps `0` NaN), and memory (`+0.0146` sleep recovery), **with an explicit open refinement identified by `exp2`**: during sensory blackouts, the Heart's phase-velocity predictor must directly drive the prediction readout rather than letting contractive cortex decay pull the estimate toward zero!

### 4.2 Mathematical Anatomy of Cognitive Terms
Within `AnthroposOrganism`, nine often-confused terms receive exact, non-overlapping mathematical definitions:

| Concept | Exact Mathematical Object in `AnthroposOrganism` | Lifetime / Update Rule |
| :--- | :--- | :--- |
| **Knowledge** | Slow couplings $W_{pq}$, biases $b_p$, and verified Bank-1 `ExecutableGene` intertwiners $(E, Q, D, \mathcal{V})$. | Changes slowly via gated contrastive learning / grounded sleep / Zone A promotion. |
| **Persistent Latent State** | Oscillatory Heart doublets $(\psi_+(t), \psi_-(t)) \in \mathbb{C}^M \times \mathbb{C}^M$ + persistent patch beliefs $x(t) \in \mathbb{R}^{K \times d}$. | Evolves continuously across silences and interruptions (`T3` ISS). |
| **Working Memory** | Warm-started active patch basin $x_{\mathcal{A}_t}$ + short-horizon `episodic_records` buffer. | `10 ms–minutes`; cleared or consolidated at sleep. |
| **Attention** | Moving seam spotlight $\mathcal{A}_t = \{p : \|u_p(t)-u_p(t-1)\| + 0.75\,\text{strain}_p + \text{cursor}_p \ge \tau_v\}$ (NOT a dense $K \times K$ attention matrix!). | Selected per step in $O(K)$ cheap checks, restricting heavy $O(\text{sweeps} \cdot |\mathcal{A}_t|)$ work. |
| **Thought** | One bounded local reconciliation trajectory $\{x_{\mathcal{A}_t}^{(0)} \to \dots \to x_{\mathcal{A}_t}^*\}$ resolving mismatch across overlapping patches without mutating slow knowledge $W$. | `1–24` settling sweeps (`< 5 ms`). |
| **Imagination** | Clamping external sensory update off and running `imagine_rollout(candidate_drives)` from saved $x_t$ without committing state or weights. | Counterfactual evaluation; **fails if $W$ does not match environment physics (`exp6` `-0.0843`)**. |
| **Learning** | Local two-phase contrastive plasticity $\Delta W_{pq} \propto (x_p^{\text{nudged}} x_q^{\text{nudged}\top} - x_p^{\text{free}} x_q^{\text{free}\top})$ gated by `aroused_mode` and myelination shield. | Distinct from fast settling; grounded by sleep replay. |
| **Action** | Motor projection $u_t = \Pi_{\text{motor}}(x_t^*, m_t)$ passed through CBF safety & efference copy. | Emitted per cognitive cycle (`40 ms` in voice). |
| **Verification** | Independent `ExternalTruthGate` + `ExecutableGene` holdout probe (`GATE`). | Never equates low internal strain (`overlap_strain ~ 0`) with truth (`T4`). |

---

## 5. Derived Geometry of the Computational Organism (`anthropos_geometry_receipt.json`)

Measured quantitatively in `prime/anthropos/geometry_lab.py` (`science_sha256 = 4d611a54...5af9`) and proven in `lean/ProjectAnthroposInvariants.lean`:

| Geometry / Structure | Exact Mathematical Property | Measured Comparison (`geometry_lab.py`) | Verdict |
| :--- | :--- | :--- | :--- |
| **12 Icosahedral Ports on $S^2$** | Minimal **spherical 5-design** (`t_design_order = 5`) and exact unit tight frame ($\kappa(P^\top P) = 1.0$). | `icosahedron_12`: `frame_cond = 1.0`, `t_design = 5` (`deg_1..5 err = 0.0`), `obs_rank = 8/8`, `obs_cond = 1.8257` vs `octahedron_6` (`obs_rank = 5/8`, `obs_cond = inf`), `fibonacci_12` (`t_design = 0`, `obs_cond = 2.1992`), `random_12` (`obs_cond = 7.6489`). | **Derived (Not Aesthetic):** 12 icosahedral ports is the smallest symmetric configuration resolving full 3D dipole + traceless quadrupole fields isotropically! |
| **Spherical vs. Toroidal Tilings** | Lean `T5`: $6F - \sum \deg(f) = 6\chi$. Sphere ($\chi=2$) forces **12 pentagons**; Torus ($\chi=0$) forces **0 net defect**. | `GP(1,0)..GP(4,0)` all equal `12` (`6*2`); `T^2` lattices with `0, 1, 2` Stone–Wales 5/7 pairs all equal `0`. | **Derived:** Closed spheres carry 12 rigid curvature defects; tori support mobile, zero-net-charge 5/7 defect dipoles! |
| **Golden-Ratio Winding $\phi^{-1}$** | Hurwitz worst-approximable irrational minimizes low-order small-denominator beat collisions. | `temporal_gram_cond` (`M=12`, `T=256`): `golden_phi_inv = 1.6639` vs `uniform_grid = 1.0` (exact orthogonal Fourier grid!) vs `rational_1_over_3 = inf` (singular!). | **Nuanced Honesty:** $\phi^{-1}$ prevents catastrophic rational collisions (`rational = inf`), while for fixed finite $T$ an exact DFT grid gives `cond = 1.0`; $\phi^{-1}$ wins when horizon $T$ is open/unknown (`ONE_BRAIN_SPEC §4.12`). |
| **Arnold Cat & Involution $J$** | $A = \begin{pmatrix}2 & 1\\ 1 & 1\end{pmatrix}$ ($\lambda_\pm = \phi^{\pm 2}$, $\det = 1$) + $J = \begin{pmatrix}1 & 0\\ -1 & -1\end{pmatrix}$ ($J^2=I$, $JAJ=A^{-1}$, Lean `T6`). | `conj_err = 0.0`, `j_sq_err = 0.0`, `lyapunov = 0.96242365`; finite $\mathbb{Z}/N\mathbb{Z}$ periods `{5:10, 8:6, 13:14, 21:8}`. | **Proven:** Exact reciprocal time-reversal conjugation between counter-rotating maps without loss of determinant. |

---

## 6. Controlled CPU Laboratory Results & Honest Negatives (`anthropos_benchmark_receipt.json`)

All runs use 5 pre-registered held-out seeds `[101, 202, 303, 404, 505]` on CPU (`science_sha256 = 53ce923d...0df3`).

### 6.1 Six-Arm Comparison (`K = 16`, `T = 160`, 30% Blackout + Regime Shift)

| Arm | Params | State (B) | CPU ms/step | Active Updates/step | Awake Frac | Overall RMSE | Blackout RMSE | Shift Recovery |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A_conventional_ssm`** | `5,056` | `2,048` | `0.0548` | `64.0` | `1.000` | `0.27753` | `0.40006` | `1.2` |
| **`B_cadence_equilibrium`** | `1,024` | `1,408` | `6.3553` | `132.02` | `1.000` | `0.23888` | `0.46234` | `1.0` |
| **`C_prime_dual_torus`** | `224` | `2,560` | `0.0725` | `64.0` | `1.000` | `0.24890` | **`0.37298`** | `3.0` |
| **`D_anthropos_heart_mind`** | `1,024` | `1,408` | `5.1489` | `114.79` | `0.794` | `0.24796` | `0.48020` | `1.0` |
| **`E_conventional_scheduler`** | `1,024` | `1,408` | `4.7303` | `117.53` | `0.814` | `0.24439` | `0.47317` | `1.0` |
| **`F1_octa6_geometry`** | `1,006` | `1,408` | `4.9554` | `114.48` | `0.793` | `0.24855` | `0.48127` | `1.0` |
| **`F2_random_aperture`** | `1,024` | `1,408` | `4.9568` | `100.91` | `0.250` | `0.24067` | `0.45959` | `1.0` |

### 6.2 Change-Proportional Scaling (`exp1`, Constant 2-Patch Change, $K = 8 \to 128$)

| Arm | `K=8` Updates/step | `K=128` Updates/step | Update Scaling (`128/8`) | CPU Time Scaling (`128/8`) | `K=128` RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`A_conventional_ssm`** | `32.0` | `512.0` | `16.000×` | `4.386×` | `0.03879` |
| **`B_cadence_equilibrium`** | `80.52` | `1306.24` | `16.223×` | `13.140×` | `0.03526` |
| **`D_anthropos_heart_mind`** | `60.86` | **`94.66`** | **`1.555×`** | **`2.423×`** | **`0.03522`** |
| **`E_conventional_scheduler`** | `80.52` | `187.55` | `2.329×` | `3.387×` | `0.03525` |

### 6.3 Memory, Conflict, Planning, Stability & Honest Negative Results
- **Sleep Consolidation (`exp4` & `exp7`):** Grounded sleep replay (`Arm D` & `E`) reduces post-distractor Task A error `0.28941 -> 0.27481` (`+0.0146` recovery), whereas ungrounded `Arm B` remains stuck at `0.28941` (`0.0` recovery).
- **Conflict & False Equilibria (`exp5`):** Adversarial self-consistent inputs trigger silent false equilibria on **`50/100`** trials (`ECE = 0.50` ungated). `ExternalTruthGate` catches **`50/50`** (`100%`), dropping false-equilibrium rate `0.50 -> 0.00` and calibration `ECE` **`0.50 -> 0.025`**.
- **Prolonged 2,000-Step Stability (`exp8`):** `0` NaN/Inf, `max_heart_energy = 0.0165`, `max_belief_norm = 2.7725`, small-gain certificate holds (`lhs = 0.0088 < rhs = 0.021336`, `q_mind = 0.644404`).
- **Four Crucial Honest Negatives (Never Hidden):**
  1. **`NEG-1` (Small-$K$ Overhead):** On small $K=16$ streams, Python patch-graph settling (`5.15 ms/step`) is `~71×` slower than vectorized `DualTorusWaveOnly` (`0.0725 ms/step`). Sparse patch settlement only wins as $K$ scales large (`K >= 128`) or when compiled to fused Metal/C kernels.
  2. **`NEG-2` (Blackout & Conventional Scheduler Parity):** At `K=16` on smooth trajectories, `E_conventional_scheduler` (`0.24439`) matches `D_anthropos_heart_mind` (`0.24796`), and pure wave `C` beats both on `blackout_rmse` (`0.37298` vs `0.48020`) because contractive equilibrium dynamics pull decaying beliefs toward zero during blackouts rather than extrapolating phase velocity.
  3. **`NEG-3` (False-Equilibrium Vulnerability):** Internal equilibrium convergence provides **zero** guarantee against consistent external deception (`coherence_equals_truth = False`).
  4. **`NEG-4` (Ungrounded Imagination Penalty in `exp6`):** Counterfactual imagination rollouts through *unaligned/random* patch couplings `W` scored worse than greedy selection (`0.44612` vs `0.36182` error, `-0.0843`), demonstrating that imagination helps planning *only* once transition weights `W` match task physics.

---

## 7. Spoken Interaction Embodiment & Plato's Key Audio Audit (`anthropos_plato_key_audio_receipt.json`)

### 7.1 Efficient Open-Weight Speech & SSM Literature Landscape
1. **SaShiMi** (Goel et al., ICML 2022): Autoregressive S4 audio generation using Hurwitz-stable diagonalized state spaces (`O(N)` per step vs transformer KV-cache).
2. **LPCNet** (Valin & Skoglund, ICASSP 2019): Linear-predictive residual + compact GRU running real-time speech synthesis on a single CPU core by offloading vocal-tract resonances to an explicit linear filter.
3. **Kyutai Mimi & Moshi** (Défossez et al., 2024): Streaming `12.5 Hz` split semantic/acoustic RVQ neural codec + full-duplex dual-stream dialogue enabling low-latency listening while speaking.
4. **Cadence `StreamReader`** (`v0.110.1`): Streaming 16 kHz -> `10 ms` log-mel -> `40 ms` settling frame loop without backpropagation.

### 7.2 Plato's Key Audit (`plato_key_exact_similarity_audit`)
On a 16-state (8-formant) dense coupled real LTI audio SSM $(A, B, C, D)$ driven by synthetic multi-formant voiced speech (`640` samples at `16 kHz`):
- **Exact Similarity Transform (`T7`):** Diagonalizing $A = V \Lambda V^{-1}$ reproduces exact input-output audio to **`max_abs_err = 1e-14`** (`rmse = 5e-15`).
- **Honest Parameter Accounting:** The dense original `(A, B, C, D)` stores **`289`** float64 scalars; diagonal complex IO parameters `(lam, B_osc, C_osc, D)` store **`97`** scalars (`2.979x` IO diagonalization), while retaining full similarity change-of-basis matrices `(V, V_inv)` costs **`609`** scalars! Similarity alone **never compresses arbitrary parameters for free**.
- **Balanced Hankel Modal Reduction:** Truncating by Hankel singular values (`[1.5599, 1.1506, ..., 8.6e-7]`) yields `r=12` (`169` params, `io_max_err = 3.28e-6 <= 1.30e-5`), `r=8` (`81` params, `io_max_err = 3.67e-5 <= 5.15e-4`), and `r=4` (`25` params, `0.0865x` size, `io_max_err = 0.1030 <= 0.4217`) — every point strictly inside the $2\sum_{k>r}\sigma_k$ Hankel bound.
- **Nonlinear Boundary Wall:** Adding input-dependent `tanh` gating yields `nonlinear_vs_linear_io_rmse = 0.185689`, proving **arbitrary nonlinear pretrained models cannot be transformed exactly into a small linear toroidal system**.

### 7.3 Streaming Voice Organism & Roadmap to Conversational Local PRIME
In `ContinuousVoiceOrganism` (`16 kHz`, `10 ms` frame hop, `40 ms` cognitive step):
- **Chiral Self-Echo Subtraction:** `177.13 dB` attenuation of known speaker reference on the microphone channel.
- **Barge-In Interruption:** External voice onset at frame `25` triggers immediate interruption at frame `25` (**`10.0 ms` latency**, `<= 40 ms` budget) while retaining persistent cortical belief state (`norm 1.0915 -> 0.3152`).
- **Clear Capability Boundary:** External pretrained codecs (`Mimi`/`Moshi`/`Whisper`) supply acoustic phoneme tokenization and high-fidelity synthesis; **PRIME natively supplies** unbroken oscillatory Heart continuity across silences, chiral echo gating, sub-40 ms barge-in arousal, change-proportional semantic patch repair, and verified Bank-1 skill execution.

**Roadmap to Local Conversational PRIME:**
1. *Stage 1 (Done on CPU):* Streaming `10 ms`/`40 ms` audio-to-`AnthroposOrganism` loop with chiral echo cancellation & barge-in (`voice_plato_lab.py`).
2. *Stage 2:* Connect local open-weight `Kyutai Mimi` (`12.5 Hz` tokens) as a swappable `Medium` feeding the 12-port acoustic observer, keeping `AnthroposOrganism` state persistent across turns.
3. *Stage 3:* Couple Heart phase-velocity extrapolation directly into blackout/silence state prediction (fixing `NEG-2`) and ground transition couplings `W` via contrastive prediction error before enabling counterfactual planning (`NEG-4`).
4. *Stage 4:* Compile fused Metal/C settling kernels so large `K >= 128` semantic patch cortices match `DualTorusWaveOnly` wall-clock speed (`< 0.2 ms/step`) while preserving `1.555x` sparse update scaling.

---

## 8. Explicit Register of Hypotheses

| ID | Hypothesis | Epistemic Status | Verification Anchor |
| :--- | :--- | :--- | :--- |
| **H-A1** | Change-proportional `MovingSeamGate` keeps active updates near-constant as world size $K$ scales `16x` (`8 -> 128`). | **`SUPPORTED`** | `anthropos_benchmark_receipt.json` (`1.555x` vs `16.223x` full settle); Lean `T8`. |
| **H-A2** | Regular 12-port icosahedron is the minimal symmetric $S^2$ tight-frame 5-design resolving full 3D dipole+quadrupole fields. | **`SUPPORTED`** | `anthropos_geometry_receipt.json` (`frame_cond = 1.0`, `t_design = 5`, `obs_rank = 8/8`). |
| **H-A3** | Coupled Heart–Mind satisfies strict small-gain stability over prolonged operation without divergence. | **`SUPPORTED` & `PROVEN`** | Lean `T1`, `T2`, `T3`; `exp8` (`2,000` steps `0` NaN, `lhs 0.0088 < rhs 0.0213`). |
| **H-A4** | Grounded sleep replay of verified high-surprise records restores distractor-damaged associative memory. | **`SUPPORTED`** | `exp4` (`+0.0146` gain vs `0.0` ungrounded). |
| **H-A5** | Internal coherence (`overlap_strain ~ 0`) guarantees truth without an external gate. | **`FALSIFIED`** | Lean `T4`; `exp5` (`50/100` false equilibria without `GATE`, `ECE 0.50 -> 0.025` with `GATE`). |
| **H-A6** | Arbitrary nonlinear pretrained audio models convert into small linear toroidal SSMs via similarity transform. | **`FALSIFIED`** | `anthropos_plato_key_audio_receipt.json` (`nl_rmse = 0.1857`); linear LTI exact (`1e-14`) + Hankel bound (`T7`). |
| **H-A7** | Toroidal Heart automatically outperforms a matched EMA scheduler & pure waves on short sensory blackouts (`K=16`). | **`FALSIFIED` / `REFINED`** | `NEG-2`: pure wave `Arm C` wins blackout (`0.373` vs `0.480`) unless Heart velocity drives blackout prediction directly. |
| **H-A8** | Unaligned counterfactual rollouts improve multi-step planning over greedy action selection. | **`FALSIFIED` / `UNRESOLVED`** | `NEG-4` (`exp6`: `-0.0843` penalty when transition `W` is random/untrained). |
| **H-A9** | Recursive System 2 self-observation outperforms a fixed recall-match threshold on metamemory beyond the recall signal. | **`UNRESOLVED / OPEN`** | Cadence `benchmarks/system2/README.md` (`0.686` vs `0.684` fixed threshold). |
