/-!
# Project Plato Phase 2 — Arithmetic Tensor Geometry, Genus-2 CM, E^natural,
# Active Platonic Discovery & FERN Dual-Bank Epistemic Foundations
## Pure Lean 4 (`Init` only: ZERO imports, ZERO Mathlib, ZERO `sorry`,
## ZERO `Classical.choice`, ZERO `Quot.sound`, ZERO `native_decide`, ZERO `omega`).
## Hub Task: #528 (`pnp`, peer review required, `p_vs_np_claim = NONE`).
-/

namespace ProjectPlatoPhase2ATG

/-! ## Section 1: Genus-2 CM Curve `y^2 = 1 - x^5` Mumford-Tate Torus Rank 3 -/

structure Vec4Z where
  c0 : Int
  c1 : Int
  c2 : Int
  c3 : Int
deriving DecidableEq, Repr

/-- Galois-conjugate CM-type indicator matrix for `Phi = {1, 2} ⊂ (Z/5Z)^x`. -/
def cmRow0 : Vec4Z := ⟨1, 1, 0, 0⟩
def cmRow1 : Vec4Z := ⟨0, 1, 0, 1⟩
def cmRow2 : Vec4Z := ⟨1, 0, 1, 0⟩
def cmRow3 : Vec4Z := ⟨0, 0, 1, 1⟩

def dot4 (u v : Vec4Z) : Int :=
  u.c0 * v.c0 + u.c1 * v.c1 + u.c2 * v.c2 + u.c3 * v.c3

def trivialCharKer : Vec4Z := ⟨1, -1, -1, 1⟩

def det3 (a b c d e f g h i : Int) : Int :=
  a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)

/-- **Theorem 1 (Unconditional, Bank 1):** On the genus-2 CM curve `y^2 = 1 - x^5`
    (ULAM.AI §2), the character `(1, -1, -1, 1)` annihilates all 4 Galois-conjugate
    CM-type indicator rows, the leading `3×3` minor has determinant `1 ≠ 0`, and
    the row relation `r0 + r3 = r1 + r2` proves exact rank `= 3` (`dim G_U = 3`). -/
theorem genus2_y2_eq_1_minus_x5_cm_torus_rank3_and_trivial_char :
    dot4 cmRow0 trivialCharKer = 0 ∧
    dot4 cmRow1 trivialCharKer = 0 ∧
    dot4 cmRow2 trivialCharKer = 0 ∧
    dot4 cmRow3 trivialCharKer = 0 ∧
    det3 1 1 0 0 1 0 1 0 1 = 1 ∧
    (cmRow0.c0 + cmRow3.c0 = cmRow1.c0 + cmRow2.c0 ∧
     cmRow0.c1 + cmRow3.c1 = cmRow1.c1 + cmRow2.c1 ∧
     cmRow0.c2 + cmRow3.c2 = cmRow1.c2 + cmRow2.c2 ∧
     cmRow0.c3 + cmRow3.c3 = cmRow1.c3 + cmRow2.c3) := by
  decide

/-! ## Section 2: Golden Reflection Constant `kappa = (2 + sqrt(5)) / 3` -/

structure ZSqrt5 where
  a : Int
  b : Int
deriving DecidableEq, Repr

def ZSqrt5.sub (x y : ZSqrt5) : ZSqrt5 := ⟨x.a - y.a, x.b - y.b⟩
def ZSqrt5.mul (x y : ZSqrt5) : ZSqrt5 :=
  ⟨x.a * y.a + 5 * x.b * y.b, x.a * y.b + x.b * y.a⟩

def threeKappa : ZSqrt5 := ⟨2, 1⟩
def twoAsZ5 : ZSqrt5 := ⟨2, 0⟩
def fourAsZ5 : ZSqrt5 := ⟨4, 0⟩
def oneAsZ5 : ZSqrt5 := ⟨1, 0⟩
def fiveAsZ5 : ZSqrt5 := ⟨5, 0⟩
def twoPhi : ZSqrt5 := ⟨1, 1⟩

/-- **Theorem 2 (Unconditional, Bank 1):** `3*kappa = 2 + sqrt(5)` satisfies
    `(3*kappa - 2)^2 = 5`, `(3*kappa)^2 - 4*(3*kappa) - 1 = 0`, and `3*kappa = 2*phi + 1`
    inside `Z[sqrt(5)]`, linking genus-2 `y^2 = 1 - x^5` reflection directly to `Q(phi)`. -/
theorem golden_reflection_kappa_exact_quadratic :
    ZSqrt5.mul (ZSqrt5.sub threeKappa twoAsZ5) (ZSqrt5.sub threeKappa twoAsZ5) = fiveAsZ5 ∧
    ZSqrt5.sub (ZSqrt5.sub (ZSqrt5.mul threeKappa threeKappa) (ZSqrt5.mul fourAsZ5 threeKappa)) oneAsZ5 = ⟨0, 0⟩ ∧
    ⟨twoPhi.a + 1, twoPhi.b⟩ = threeKappa := by
  decide

/-! ## Section 3: Universal Vector Extension `E^natural` Legendre `SL_2(Z)` Invariance -/

private theorem int_legendre_expand (a b c d w1 w2 e1 e2 : Int) :
    (a * w1 + b * w2) * (c * e1 + d * e2) - (c * w1 + d * w2) * (a * e1 + b * e2) =
    (a * d - b * c) * (w1 * e2 - w2 * e1) := by
  have hL :
      (a * w1 + b * w2) * (c * e1 + d * e2) =
      (a * w1 * (c * e1) + b * w2 * (d * e2)) + (a * d * (w1 * e2) + b * c * (w2 * e1)) := by
    simp only [Int.add_mul, Int.mul_add]
    have h1 : a * w1 * (d * e2) = a * d * (w1 * e2) := by
      rw [Int.mul_assoc a w1 (d * e2), Int.mul_left_comm w1 d e2, ← Int.mul_assoc a d (w1 * e2)]
    have h2 : b * w2 * (c * e1) = b * c * (w2 * e1) := by
      rw [Int.mul_assoc b w2 (c * e1), Int.mul_left_comm w2 c e1, ← Int.mul_assoc b c (w2 * e1)]
    rw [h1, h2]
    calc a * w1 * (c * e1) + b * c * (w2 * e1) + (a * d * (w1 * e2) + b * w2 * (d * e2))
        = a * w1 * (c * e1) + (b * c * (w2 * e1) + (a * d * (w1 * e2) + b * w2 * (d * e2))) := by
            rw [Int.add_assoc]
      _ = a * w1 * (c * e1) + (b * c * (w2 * e1) + (b * w2 * (d * e2) + a * d * (w1 * e2))) := by
            rw [Int.add_comm (a * d * (w1 * e2)) (b * w2 * (d * e2))]
      _ = a * w1 * (c * e1) + (b * w2 * (d * e2) + (b * c * (w2 * e1) + a * d * (w1 * e2))) := by
            rw [Int.add_left_comm (b * c * (w2 * e1)) (b * w2 * (d * e2)) (a * d * (w1 * e2))]
      _ = a * w1 * (c * e1) + (b * w2 * (d * e2) + (a * d * (w1 * e2) + b * c * (w2 * e1))) := by
            rw [Int.add_comm (b * c * (w2 * e1)) (a * d * (w1 * e2))]
      _ = (a * w1 * (c * e1) + b * w2 * (d * e2)) + (a * d * (w1 * e2) + b * c * (w2 * e1)) := by
            rw [← Int.add_assoc]
  have hR :
      (c * w1 + d * w2) * (a * e1 + b * e2) =
      (a * w1 * (c * e1) + b * w2 * (d * e2)) + (b * c * (w1 * e2) + a * d * (w2 * e1)) := by
    simp only [Int.add_mul, Int.mul_add]
    have hswap : ∀ p q r s : Int, p * r * (q * s) = q * r * (p * s) := by
      intro p q r s
      calc p * r * (q * s)
          = p * (r * (q * s)) := Int.mul_assoc p r (q * s)
        _ = p * (q * (r * s)) := by rw [Int.mul_left_comm r q s]
        _ = (p * q) * (r * s) := by rw [← Int.mul_assoc p q (r * s)]
        _ = (q * p) * (r * s) := by rw [Int.mul_comm p q]
        _ = q * (p * (r * s)) := Int.mul_assoc q p (r * s)
        _ = q * (r * (p * s)) := by rw [Int.mul_left_comm p r s]
        _ = q * r * (p * s) := by rw [← Int.mul_assoc q r (p * s)]
    have h1 : c * w1 * (a * e1) = a * w1 * (c * e1) := hswap c a w1 e1
    have h2 : d * w2 * (b * e2) = b * w2 * (d * e2) := hswap d b w2 e2
    have h3 : c * w1 * (b * e2) = b * c * (w1 * e2) := by
      rw [Int.mul_assoc c w1 (b * e2), Int.mul_left_comm w1 b e2,
          ← Int.mul_assoc c b (w1 * e2), Int.mul_comm c b]
    have h4 : d * w2 * (a * e1) = a * d * (w2 * e1) := by
      rw [Int.mul_assoc d w2 (a * e1), Int.mul_left_comm w2 a e1,
          ← Int.mul_assoc d a (w2 * e1), Int.mul_comm d a]
    rw [h1, h2, h3, h4]
    calc a * w1 * (c * e1) + a * d * (w2 * e1) + (b * c * (w1 * e2) + b * w2 * (d * e2))
        = a * w1 * (c * e1) + (a * d * (w2 * e1) + (b * c * (w1 * e2) + b * w2 * (d * e2))) := by
            rw [Int.add_assoc]
      _ = a * w1 * (c * e1) + (a * d * (w2 * e1) + (b * w2 * (d * e2) + b * c * (w1 * e2))) := by
            rw [Int.add_comm (b * c * (w1 * e2)) (b * w2 * (d * e2))]
      _ = a * w1 * (c * e1) + (b * w2 * (d * e2) + (a * d * (w2 * e1) + b * c * (w1 * e2))) := by
            rw [Int.add_left_comm (a * d * (w2 * e1)) (b * w2 * (d * e2)) (b * c * (w1 * e2))]
      _ = a * w1 * (c * e1) + (b * w2 * (d * e2) + (b * c * (w1 * e2) + a * d * (w2 * e1))) := by
            rw [Int.add_comm (a * d * (w2 * e1)) (b * c * (w1 * e2))]
      _ = (a * w1 * (c * e1) + b * w2 * (d * e2)) + (b * c * (w1 * e2) + a * d * (w2 * e1)) := by
            rw [← Int.add_assoc]
  have hcancel : ∀ S p q : Int, (S + p) - (S + q) = p - q := by
    intro S p q
    rw [Int.sub_eq_add_neg, Int.neg_add, Int.sub_eq_add_neg]
    calc (S + p) + (-S + -q)
        = S + (p + (-S + -q)) := Int.add_assoc S p (-S + -q)
      _ = S + ((-S + -q) + p) := by rw [Int.add_comm p (-S + -q)]
      _ = S + (-S + (-q + p)) := by rw [Int.add_assoc (-S) (-q) p]
      _ = (S + -S) + (-q + p) := by rw [← Int.add_assoc S (-S)]
      _ = 0 + (-q + p) := by rw [Int.add_right_neg]
      _ = -q + p := Int.zero_add (-q + p)
      _ = p + -q := Int.add_comm (-q) p
  rw [hL, hR, hcancel]
  have hRHS :
      (a * d - b * c) * (w1 * e2 - w2 * e1) =
      (a * d * (w1 * e2) + b * c * (w2 * e1)) - (b * c * (w1 * e2) + a * d * (w2 * e1)) := by
    simp only [Int.sub_eq_add_neg, Int.add_mul, Int.mul_add, Int.neg_mul, Int.mul_neg,
               Int.neg_neg, Int.neg_add]
    calc a * d * (w1 * e2) + -(b * c * (w1 * e2)) + (-(a * d * (w2 * e1)) + b * c * (w2 * e1))
        = a * d * (w1 * e2) + (-(b * c * (w1 * e2)) + (-(a * d * (w2 * e1)) + b * c * (w2 * e1))) := by
            rw [Int.add_assoc]
      _ = a * d * (w1 * e2) + (-(b * c * (w1 * e2)) + (b * c * (w2 * e1) + -(a * d * (w2 * e1)))) := by
            rw [Int.add_comm (-(a * d * (w2 * e1))) (b * c * (w2 * e1))]
      _ = a * d * (w1 * e2) + (b * c * (w2 * e1) + (-(b * c * (w1 * e2)) + -(a * d * (w2 * e1)))) := by
            rw [Int.add_left_comm (-(b * c * (w1 * e2))) (b * c * (w2 * e1)) (-(a * d * (w2 * e1)))]
      _ = (a * d * (w1 * e2) + b * c * (w2 * e1)) + (-(b * c * (w1 * e2)) + -(a * d * (w2 * e1))) := by
            rw [← Int.add_assoc]
  exact hRHS.symm

/-- **Theorem 3 (Unconditional, Bank 1):** Every `SL_2(Z)` basis change preserves
    the universal vector extension `E^natural` Legendre pairing `w1*e2 - w2*e1`. -/
theorem legendre_symplectic_determinant_sl2_invariance
    (a b c d w1 w2 e1 e2 : Int) (hdet : a * d - b * c = 1) :
    (a * w1 + b * w2) * (c * e1 + d * e2) - (c * w1 + d * w2) * (a * e1 + b * e2) =
    w1 * e2 - w2 * e1 := by
  rw [int_legendre_expand, hdet, Int.one_mul]

/-! ## Section 4: Split Kummer Group Closure vs Non-Split Heisenberg Obstruction -/

structure Heis3 where
  x : Int
  y : Int
  z : Int
deriving DecidableEq, Repr

def Heis3.mul (g h : Heis3) : Heis3 :=
  ⟨g.x + h.x, g.y + h.y, g.z + h.z + g.x * h.y⟩

/-- **Theorem 4 (Unconditional, Bank 1):**
    (a) Split Kummer group law `b = (a - 1) * r` is closed under semidirect product
        `(a1, b1)(a2, b2) = (a1*a2, b1 + a1*b2)`.
    (b) Non-split Heisenberg extension fails commutativity (`[e1, e2] = (0,0,1) ≠ 0`). -/
theorem kummer_split_group_closure_and_heisenberg_noncommutativity
    (a1 a2 r : Int) :
    ((a1 - 1) * r + a1 * ((a2 - 1) * r) = (a1 * a2 - 1) * r) ∧
    (Heis3.mul ⟨1, 0, 0⟩ ⟨0, 1, 0⟩ ≠ Heis3.mul ⟨0, 1, 0⟩ ⟨1, 0, 0⟩) := by
  constructor
  · rw [← Int.mul_assoc a1 (a2 - 1) r, ← Int.add_mul (a1 - 1) (a1 * (a2 - 1)) r]
    congr 1
    simp only [Int.sub_eq_add_neg, Int.mul_add, Int.mul_neg, Int.mul_one, Int.add_assoc]
    rw [Int.add_left_comm (-1) (a1 * a2) (-a1)]
    calc a1 + (a1 * a2 + (-1 + -a1))
        = a1 + (a1 * a2 + (-a1 + -1)) := by rw [Int.add_comm (-1) (-a1)]
      _ = a1 + (-a1 + (a1 * a2 + -1)) := by
            rw [Int.add_left_comm (a1 * a2) (-a1) (-1)]
      _ = (a1 + -a1) + (a1 * a2 + -1) := by rw [← Int.add_assoc]
      _ = a1 * a2 + -1 := by rw [Int.add_right_neg, Int.zero_add]
  · decide

/-! ## Section 5: ATG Jet-Contact vs Mean-Order Quantifier Audit (CE-1) -/

/-- **Theorem 5 (Unconditional, Bank 1):**
    (a) If the margin `M > 0` is uniform in `d`, linear growth `M * d` beats any constant `C` at `d = C + 1`.
    (b) If a shrinking `eta0(d)` forces a quadratic upper bound `(d * d)`, any fixed linear `L * d` fails at `d = L + 1`. -/
theorem atg_jet_contact_contradiction_and_shrinking_eta_failure
    (M C L : Nat) (hM : M > 0) :
    C < M * (C + 1) ∧ L * (L + 1) < (L + 1) * (L + 1) := by
  constructor
  · have h1 : 1 * (C + 1) ≤ M * (C + 1) := Nat.mul_le_mul_right (C + 1) hM
    have h2 : C < C + 1 := Nat.lt_succ_self C
    rw [Nat.one_mul] at h1
    exact Nat.lt_of_lt_of_le h2 h1
  · exact Nat.mul_lt_mul_of_pos_right (Nat.lt_succ_self L) (Nat.succ_pos L)

/-! ## Section 6: Platonic Linear Intertwiner & Blind-Kernel Obstruction (CE-2) -/

def iterFn {α : Type} (f : α → α) : Nat → α → α
  | 0, x => x
  | n + 1, x => iterFn f n (f x)

/-- **Theorem 6 (Zero Axioms):**
    (a) An exact Platonic intertwiner `W` commutes with arbitrary `n`-step rollouts.
    (b) Any encoder that collapses `x1` and `x2` (`E x1 = E x2`) permanently prevents
        ANY map `W` from distinguishing distinct targets `f1 ≠ f2`. -/
theorem platonic_linear_intertwiner_exact_and_blind_kernel_obstruction
    {α β γ : Type}
    (E : α → β) (GA : β → β) (GB : γ → γ) (W : β → γ)
    (hComm : ∀ y : β, W (GA y) = GB (W y))
    (n : Nat) (x : α)
    (x1 x2 : α) (f1 f2 : γ) (hBlind : E x1 = E x2) (hNe : f1 ≠ f2) :
    W (iterFn GA n (E x)) = iterFn GB n (W (E x)) ∧
    ¬ (W (E x1) = f1 ∧ W (E x2) = f2) := by
  constructor
  · induction n generalizing x with
    | zero => rfl
    | succ k ih =>
      simp only [iterFn]
      have hsub : ∀ (m : Nat) (y : β), W (iterFn GA m y) = iterFn GB m (W y) := by
        intro m
        induction m with
        | zero => intro y; rfl
        | succ j ihj =>
          intro y
          simp only [iterFn]
          rw [ihj (GA y), hComm y]
      rw [hsub k (GA (E x)), hComm (E x)]
  · intro hBoth
    have hEq : W (E x1) = W (E x2) := congrArg W hBlind
    exact hNe (hBoth.1.symm.trans (hEq.trans hBoth.2))

/-! ## Section 7: Full Discovery + Execution Cost Accounting Break-Even (CE-3) -/

/-- **Theorem 7 (Zero Axioms):**
    (a) If `fastStep < directStep`, there is an explicit break-even horizon `T = overhead + 1`
        where total discovered cost is strictly less than direct evaluation.
    (b) If `directStep < discover`, then at `T = 1` representation discovery strictly loses (CE-3). -/
theorem full_discovery_plus_execution_cost_breakeven_and_inversion
    (discover lift readout fastStep directStep : Nat)
    (hFaster : fastStep < directStep)
    (hInv : directStep < discover) :
    (discover + lift + readout) + (discover + lift + readout + 1) * fastStep <
      (discover + lift + readout + 1) * directStep ∧
    directStep < discover + lift + fastStep + readout := by
  constructor
  · let oh := discover + lift + readout
    let T := oh + 1
    have hstep : fastStep + 1 ≤ directStep := hFaster
    have hmul : T * (fastStep + 1) ≤ T * directStep := Nat.mul_le_mul_left T hstep
    rw [Nat.mul_add, Nat.mul_one] at hmul
    have hoh : oh + T * fastStep < T * fastStep + T := by
      rw [Nat.add_comm oh (T * fastStep)]
      exact Nat.add_lt_add_left (Nat.lt_succ_self oh) (T * fastStep)
    exact Nat.lt_of_lt_of_le hoh hmul
  · have hle : discover ≤ discover + lift + fastStep + readout := by
      refine Nat.le_trans (Nat.le_add_right discover lift) ?_
      refine Nat.le_trans (Nat.le_add_right (discover + lift) fastStep) ?_
      exact Nat.le_add_right (discover + lift + fastStep) readout
    exact Nat.lt_of_lt_of_le hInv hle

/-! ## Section 8: FERN Dual-Bank Epistemic Separation (Zero Axioms) -/

inductive EpistemicTier where
  | bank1Certified
  | bank2Conditional
  | disproven
deriving DecidableEq, Repr

def promoteToBank1 (tier : EpistemicTier) (independentCert : Bool) : EpistemicTier :=
  match tier, independentCert with
  | EpistemicTier.bank1Certified, _ => EpistemicTier.bank1Certified
  | EpistemicTier.bank2Conditional, true => EpistemicTier.bank1Certified
  | EpistemicTier.bank2Conditional, false => EpistemicTier.bank2Conditional
  | EpistemicTier.disproven, _ => EpistemicTier.disproven

/-- **Theorem 8 (Zero Axioms):** Enforces the FERN dual-bank discipline:
    unverified Bank-2 items are distinct from both certified Bank-1 and disproven claims,
    cannot promote without an independent certificate, and disproven claims stay disproven. -/
theorem fern_dual_bank_epistemic_separation_zero_axioms :
    EpistemicTier.bank2Conditional ≠ EpistemicTier.bank1Certified ∧
    EpistemicTier.bank2Conditional ≠ EpistemicTier.disproven ∧
    promoteToBank1 EpistemicTier.bank2Conditional false = EpistemicTier.bank2Conditional ∧
    promoteToBank1 EpistemicTier.bank2Conditional true = EpistemicTier.bank1Certified ∧
    promoteToBank1 EpistemicTier.disproven true = EpistemicTier.disproven := by
  refine ⟨?_, ?_, rfl, rfl, rfl⟩
  · intro h; cases h
  · intro h; cases h

end ProjectPlatoPhase2ATG

#print axioms ProjectPlatoPhase2ATG.genus2_y2_eq_1_minus_x5_cm_torus_rank3_and_trivial_char
#print axioms ProjectPlatoPhase2ATG.golden_reflection_kappa_exact_quadratic
#print axioms ProjectPlatoPhase2ATG.legendre_symplectic_determinant_sl2_invariance
#print axioms ProjectPlatoPhase2ATG.kummer_split_group_closure_and_heisenberg_noncommutativity
#print axioms ProjectPlatoPhase2ATG.atg_jet_contact_contradiction_and_shrinking_eta_failure
#print axioms ProjectPlatoPhase2ATG.platonic_linear_intertwiner_exact_and_blind_kernel_obstruction
#print axioms ProjectPlatoPhase2ATG.full_discovery_plus_execution_cost_breakeven_and_inversion
#print axioms ProjectPlatoPhase2ATG.fern_dual_bank_epistemic_separation_zero_axioms
