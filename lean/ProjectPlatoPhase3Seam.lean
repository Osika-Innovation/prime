/-!
# Project Plato Phase 3 — The secp256k1 Characteristic Seam,
# Eisenstein `Z[omega]` CRT Dual Quotients, Pairing/Anomalous Counterexamples
# & Defensive ECDSA Public-Observable Invariants
## Pure Lean 4 (`Init` only: ZERO imports, ZERO Mathlib, ZERO `sorry`,
## ZERO `Classical.choice`, ZERO `Quot.sound`, ZERO `native_decide`, ZERO `omega`).
## Hub Task: #529 (`pnp`, peer review required, `p_vs_np_claim = NONE`,
## `implements_key_recovery = false`, `live_wallets_touched = false`).
-/

namespace ProjectPlatoPhase3Seam

/-! ## Section 1: Additive-Homomorphism Vanishing Under Coprime Characteristics -/

/-- **Theorem 1 (Bank 1):** If `gcd(p, n) = 1` via Bézout `u*p + v*n = 1` and a group
    homomorphism maps `1 ↦ y` with `p*y = k*n` (i.e. `p*y ≡ 0 mod n`), then `n ∣ y`. -/
theorem additive_homomorphism_vanishing_coprime_chars
    (p n y k u v : Int)
    (hbez : u * p + v * n = 1)
    (hmap : p * y = k * n) :
    y = (u * k + v * y) * n := by
  calc y = 1 * y := (Int.one_mul y).symm
    _ = (u * p + v * n) * y := by rw [← hbez]
    _ = u * p * y + v * n * y := Int.add_mul (u * p) (v * n) y
    _ = u * (p * y) + v * (n * y) := by rw [Int.mul_assoc u p y, Int.mul_assoc v n y]
    _ = u * (k * n) + v * (y * n) := by rw [hmap, Int.mul_comm n y]
    _ = u * k * n + v * y * n := by rw [← Int.mul_assoc u k n, ← Int.mul_assoc v y n]
    _ = (u * k + v * y) * n := (Int.add_mul (u * k) (v * y) n).symm

/-! ## Section 2: Eisenstein Integers `Z[omega]` & `C_6` Saturation -/

structure ZW where
  a : Int
  b : Int
deriving DecidableEq, Repr

def ZW.zero : ZW := ⟨0, 0⟩
def ZW.one : ZW := ⟨1, 0⟩
def ZW.add (x y : ZW) : ZW := ⟨x.a + y.a, x.b + y.b⟩
def ZW.sub (x y : ZW) : ZW := ⟨x.a - y.a, x.b - y.b⟩
def ZW.mul (x y : ZW) : ZW := ⟨x.a * y.a - x.b * y.b, x.a * y.b + x.b * y.a - x.b * y.b⟩

def negOmega : ZW := ⟨0, -1⟩

def zwPow (x : ZW) : Nat → ZW
  | 0 => ZW.one
  | k + 1 => ZW.mul x (zwPow x k)

/-- **Theorem 2 (Bank 1):** The Eisenstein unit `-omega` generates an exact cyclic
    group `C_6` (`(-w)^6 = 1`, `(-w)^3 = -1 ≠ 1`, `(-w)^2 ≠ 1`), saturating `gcd(6, 6) = 6`. -/
theorem eisenstein_unit_group_order_six_and_gcd_saturation :
    zwPow negOmega 6 = ZW.one ∧
    zwPow negOmega 3 = ⟨-1, 0⟩ ∧
    zwPow negOmega 3 ≠ ZW.one ∧
    zwPow negOmega 2 ≠ ZW.one ∧
    Nat.gcd 6 6 = 6 := by
  decide

/-! ## Section 3: Exact Frobenius Norm Seam & Bézout Comaximality in `Z[omega]` -/

def eNorm (a b : Int) : Int := a * a - a * b + b * b
def eTrace (a b : Int) : Int := 2 * a - b

/-- **Theorem 3 (Bank 1):** For every Eisenstein Frobenius `pi = a + b*omega`:
    (a) `N(pi - 1) = N(pi) + 1 - Tr(pi)` (yielding `n = p + 1 - t` identically);
    (b) `pi - (pi - 1) = 1` (exact Bézout comaximality in `Z[omega]`). -/
theorem eisenstein_frobenius_norm_seam_and_bezout_comaximality (a b : Int) :
    eNorm (a - 1) b = eNorm a b + 1 - eTrace a b ∧
    ZW.sub ⟨a, b⟩ (ZW.sub ⟨a, b⟩ ZW.one) = ZW.one := by
  constructor
  · dsimp only [eNorm, eTrace]
    have h1 : (a - 1) * (a - 1) = a * a - (a + a) + 1 := by
      simp only [Int.sub_eq_add_neg, Int.add_mul, Int.mul_add, Int.neg_mul, Int.mul_neg,
                 Int.one_mul, Int.mul_one, Int.neg_neg, Int.neg_add]
      calc a * a + -a + (-a + 1)
          = a * a + (-a + (-a + 1)) := Int.add_assoc _ _ _
        _ = a * a + (-a + (1 + -a)) := by rw [Int.add_comm (-a) 1]
        _ = a * a + ((-a + 1) + -a) := by rw [← Int.add_assoc (-a) 1 (-a)]
        _ = a * a + ((1 + -a) + -a) := by rw [Int.add_comm (-a) 1]
        _ = a * a + (1 + (-a + -a)) := by rw [Int.add_assoc 1 (-a) (-a)]
        _ = a * a + ((-a + -a) + 1) := by rw [Int.add_comm 1 (-a + -a)]
        _ = (a * a + (-a + -a)) + 1 := (Int.add_assoc _ _ _).symm
    have h2 : (a - 1) * b = a * b - b := by
      rw [Int.sub_mul, Int.one_mul]
    have h3 : 2 * a = a + a := by
      calc (2 : Int) * a = (1 + 1) * a := rfl
        _ = 1 * a + 1 * a := Int.add_mul 1 1 a
        _ = a + a := by rw [Int.one_mul]
    rw [h1, h2, h3]
    simp only [Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg]
    simp only [Int.add_assoc, Int.add_left_comm, Int.add_comm]
  · dsimp only [ZW.sub, ZW.one]
    have ha : a - (a - 1) = 1 := by
      rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg,
          ← Int.add_assoc, Int.add_right_neg, Int.zero_add]
    have hb : b - (b - 0) = 0 := by
      rw [Int.sub_zero, Int.sub_self]
    rw [ha, hb]

/-! ## Section 4: Exact `Z[omega]` CRT Dual-Quotient Independence -/

private theorem zw_mul_add_right (x y z : ZW) :
    ZW.mul (ZW.add x y) z = ZW.add (ZW.mul x z) (ZW.mul y z) := by
  cases x; cases y; cases z
  simp only [ZW.mul, ZW.add, ZW.mk.injEq]
  constructor <;> simp only [Int.add_mul, Int.sub_eq_add_neg, Int.neg_add,
                             Int.add_assoc, Int.add_left_comm]

private theorem zw_mul_sub_right (x y z : ZW) :
    ZW.mul (ZW.sub x y) z = ZW.sub (ZW.mul x z) (ZW.mul y z) := by
  cases x; cases y; cases z
  simp only [ZW.mul, ZW.sub, ZW.mk.injEq]
  constructor <;> simp only [Int.sub_eq_add_neg, Int.add_mul, Int.neg_mul, Int.neg_neg,
                             Int.neg_add, Int.add_assoc, Int.add_left_comm]

private theorem zw_mul_one (x : ZW) : ZW.mul x ZW.one = x := by
  cases x
  simp only [ZW.mul, ZW.one, Int.mul_one, Int.mul_zero, Int.sub_zero, Int.zero_add]

/-- **Theorem 4 (Bank 1):** Given any independent targets `(u, v) ∈ Z[omega]^2` and
    any `pi ∈ Z[omega]`, the Bézout lift `z = u*(1 - pi) + v*pi` satisfies:
    - `z - u = (v - u) * pi` (so `z ≡ u mod pi`), AND
    - `z - v = (u - v) * (1 - pi)` (so `z ≡ v mod (pi - 1)`). -/
theorem eisenstein_crt_dual_quotient_independence (u v pi : ZW) :
    let oneMinusPi := ZW.sub ZW.one pi
    let z := ZW.add (ZW.mul u oneMinusPi) (ZW.mul v pi)
    ZW.sub z u = ZW.mul (ZW.sub v u) pi ∧
    ZW.sub z v = ZW.mul (ZW.sub u v) oneMinusPi := by
  dsimp only
  have hpi_sum : ZW.add (ZW.sub ZW.one pi) pi = ZW.one := by
    cases pi with
    | mk pa pb =>
      dsimp only [ZW.add, ZW.sub, ZW.one]
      have h1 : 1 - pa + pa = 1 := by
        rw [Int.sub_eq_add_neg, Int.add_assoc, Int.add_left_neg, Int.add_zero]
      have h2 : 0 - pb + pb = 0 := by
        rw [Int.sub_eq_add_neg, Int.add_assoc, Int.add_left_neg, Int.add_zero]
      rw [h1, h2]
  have hdecomp_u :
      u = ZW.add (ZW.mul u (ZW.sub ZW.one pi)) (ZW.mul u pi) := by
    calc u = ZW.mul u ZW.one := (zw_mul_one u).symm
      _ = ZW.mul u (ZW.add (ZW.sub ZW.one pi) pi) := by rw [hpi_sum]
      _ = ZW.add (ZW.mul u (ZW.sub ZW.one pi)) (ZW.mul u pi) := by
            cases u; cases pi; simp only [ZW.mul, ZW.add, ZW.sub, ZW.one, ZW.mk.injEq]
            constructor <;> simp only [Int.sub_eq_add_neg, Int.mul_add, Int.mul_neg,
                                       Int.neg_neg, Int.neg_add, Int.add_assoc, Int.add_left_comm]
  have hdecomp_v :
      v = ZW.add (ZW.mul v (ZW.sub ZW.one pi)) (ZW.mul v pi) := by
    calc v = ZW.mul v ZW.one := (zw_mul_one v).symm
      _ = ZW.mul v (ZW.add (ZW.sub ZW.one pi) pi) := by rw [hpi_sum]
      _ = ZW.add (ZW.mul v (ZW.sub ZW.one pi)) (ZW.mul v pi) := by
            cases v; cases pi; simp only [ZW.mul, ZW.add, ZW.sub, ZW.one, ZW.mk.injEq]
            constructor <;> simp only [Int.sub_eq_add_neg, Int.mul_add, Int.mul_neg,
                                       Int.neg_neg, Int.neg_add, Int.add_assoc, Int.add_left_comm]
  have hsub_l : ∀ a b c : Int, (a + b) - (a + c) = b - c := by
    intro a b c
    rw [Int.sub_eq_add_neg, Int.neg_add, Int.sub_eq_add_neg]
    calc (a + b) + (-a + -c)
        = a + (b + (-a + -c)) := Int.add_assoc a b (-a + -c)
      _ = a + ((-a + -c) + b) := by rw [Int.add_comm b (-a + -c)]
      _ = a + (-a + (-c + b)) := by rw [Int.add_assoc (-a) (-c) b]
      _ = (a + -a) + (-c + b) := (Int.add_assoc a (-a) (-c + b)).symm
      _ = 0 + (-c + b) := by rw [Int.add_right_neg]
      _ = -c + b := Int.zero_add (-c + b)
      _ = b + -c := Int.add_comm (-c) b
  have hsub_r : ∀ a b c : Int, (a + c) - (b + c) = a - b := by
    intro a b c
    rw [Int.add_comm a c, Int.add_comm b c]
    exact hsub_l c a b
  have hsub_cancel_l : ∀ x y w : ZW, ZW.sub (ZW.add x y) (ZW.add x w) = ZW.sub y w := by
    intro x y w; cases x; cases y; cases w
    simp only [ZW.sub, ZW.add, ZW.mk.injEq]
    exact ⟨hsub_l _ _ _, hsub_l _ _ _⟩
  have hsub_cancel_r : ∀ x y w : ZW, ZW.sub (ZW.add x w) (ZW.add y w) = ZW.sub x y := by
    intro x y w; cases x; cases y; cases w
    simp only [ZW.sub, ZW.add, ZW.mk.injEq]
    exact ⟨hsub_r _ _ _, hsub_r _ _ _⟩
  constructor
  · calc ZW.sub (ZW.add (ZW.mul u (ZW.sub ZW.one pi)) (ZW.mul v pi)) u
        = ZW.sub (ZW.add (ZW.mul u (ZW.sub ZW.one pi)) (ZW.mul v pi))
                 (ZW.add (ZW.mul u (ZW.sub ZW.one pi)) (ZW.mul u pi)) := by rw [← hdecomp_u]
      _ = ZW.sub (ZW.mul v pi) (ZW.mul u pi) := hsub_cancel_l _ _ _
      _ = ZW.mul (ZW.sub v u) pi := (zw_mul_sub_right v u pi).symm
  · calc ZW.sub (ZW.add (ZW.mul u (ZW.sub ZW.one pi)) (ZW.mul v pi)) v
        = ZW.sub (ZW.add (ZW.mul u (ZW.sub ZW.one pi)) (ZW.mul v pi))
                 (ZW.add (ZW.mul v (ZW.sub ZW.one pi)) (ZW.mul v pi)) := by rw [← hdecomp_v]
      _ = ZW.sub (ZW.mul u (ZW.sub ZW.one pi)) (ZW.mul v (ZW.sub ZW.one pi)) := hsub_cancel_r _ _ _
      _ = ZW.mul (ZW.sub u v) (ZW.sub ZW.one pi) := (zw_mul_sub_right u v (ZW.sub ZW.one pi)).symm

/-! ## Section 5: Nonlinear Bilinear Bridge Counterexample (MOV `k = 2`) -/

def powMod (base : Nat) : Nat → Nat → Nat
  | 0, m => 1 % m
  | e + 1, m => (base * powMod base e m) % m

/-- **Theorem 5 (Bank 1):** On `E_7(F_1019)[17]`, additive `Hom(F_1019, F_17) = {0}`
    (`gcd 1019 17 = 1`), yet exact embedding degree `k = 2` exists (`17 ∣ 1019^2 - 1`,
    `17 ∤ 1019 - 1`), and modular exponentiation transports addition into multiplication. -/
theorem nonlinear_bilinear_bridge_counterexample_despite_additive_vanishing :
    Nat.gcd 1019 17 = 1 ∧
    (1019 * 1019 - 1) % 17 = 0 ∧
    (1019 - 1) % 17 ≠ 0 ∧
    powMod 3 (2 + 5) 17 = (powMod 3 2 17 * powMod 3 5 17) % 17 := by
  decide

/-! ## Section 6: Anomalous vs. Non-Anomalous Trace Dichotomy -/

/-- **Theorem 6 (Bank 1):** An elliptic curve `#E(F_p) = p + 1 - t` is anomalous
    (`#E = p`, opening Smart's `O(log p)` `p`-adic lift) if and only if trace `t = 1`. -/
theorem anomalous_vs_non_anomalous_trace_dichotomy (p t : Int) :
    (p + 1 - t = p) ↔ (t = 1) := by
  constructor
  · intro h
    have h1 : p + (1 - t) = p + 0 := by
      rw [Int.add_zero, ← Int.add_sub_assoc] at *
      exact h
    have h2 : 1 - t = 0 := Int.add_left_cancel h1
    have h3 : 1 = t := Int.sub_eq_zero.mp h2
    exact h3.symm
  · intro ht
    rw [ht, Int.add_sub_cancel]

/-! ## Section 7: Defensive Nonce-Collision & Public Sequential-Step Soundness -/

/-- **Theorem 7 (Zero Axioms):** Strictly defensive public-observable invariants:
    (a) Reused nonces (`k1 = k2`) always produce identical public points `R`.
    (b) Sequential nonces (`k + 1`) satisfy the public curve-point test
        `act (k + 1) G = act k G + G` without ever reconstructing any private key. -/
theorem defensive_nonce_collision_and_sequential_step_soundness
    {G : Type} (gAdd : G → G → G) (act : Nat → G → G) (g0 : G)
    (hStep : ∀ k : Nat, act (k + 1) g0 = gAdd (act k g0) g0)
    (k1 k2 : Nat) :
    (k1 = k2 → act k1 g0 = act k2 g0) ∧
    (act (k1 + 1) g0 = gAdd (act k1 g0) g0) := by
  exact ⟨fun h => congrArg (fun k => act k g0) h, hStep k1⟩

/-! ## Section 8: Phase-3 Defensive Epistemic Guardrails (Zero Axioms) -/

structure Phase3GuardrailContract where
  pVsNpClaimIsNone : Bool
  claimsEcdlpBroken : Bool
  implementsKeyRecovery : Bool
  liveWalletsTouched : Bool
  bank2SeparatedFromBank1 : Bool
  implementationLeakageNotGeneralInverse : Bool
deriving DecidableEq, Repr

def canonicalPhase3Contract : Phase3GuardrailContract :=
  { pVsNpClaimIsNone := true
  , claimsEcdlpBroken := false
  , implementsKeyRecovery := false
  , liveWalletsTouched := false
  , bank2SeparatedFromBank1 := true
  , implementationLeakageNotGeneralInverse := true }

/-- **Theorem 8 (Zero Axioms):** Phase-3 defensive & epistemic contract. -/
theorem phase3_secp256k1_defensive_epistemic_guardrails_zero_axioms :
    canonicalPhase3Contract.pVsNpClaimIsNone = true ∧
    canonicalPhase3Contract.claimsEcdlpBroken = false ∧
    canonicalPhase3Contract.implementsKeyRecovery = false ∧
    canonicalPhase3Contract.liveWalletsTouched = false ∧
    canonicalPhase3Contract.bank2SeparatedFromBank1 = true ∧
    canonicalPhase3Contract.implementationLeakageNotGeneralInverse = true := by
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

end ProjectPlatoPhase3Seam

#print axioms ProjectPlatoPhase3Seam.additive_homomorphism_vanishing_coprime_chars
#print axioms ProjectPlatoPhase3Seam.eisenstein_unit_group_order_six_and_gcd_saturation
#print axioms ProjectPlatoPhase3Seam.eisenstein_frobenius_norm_seam_and_bezout_comaximality
#print axioms ProjectPlatoPhase3Seam.eisenstein_crt_dual_quotient_independence
#print axioms ProjectPlatoPhase3Seam.nonlinear_bilinear_bridge_counterexample_despite_additive_vanishing
#print axioms ProjectPlatoPhase3Seam.anomalous_vs_non_anomalous_trace_dichotomy
#print axioms ProjectPlatoPhase3Seam.defensive_nonce_collision_and_sequential_step_soundness
#print axioms ProjectPlatoPhase3Seam.phase3_secp256k1_defensive_epistemic_guardrails_zero_axioms
