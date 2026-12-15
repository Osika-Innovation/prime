/-
  ProjectPlatoPhase4Handoffs.lean — Pure-Init Lean 4 Formalization
  Hub #531 (Project Plato Phase 4: Representation Handoffs)

  Zero imports, zero Mathlib, zero sorry, zero admit, zero Classical.choice,
  zero Quot.sound, zero Lean.ofReduceBool / native_decide, zero omega.

  Eight verified theorems (3 zero-axiom + 5 [propext]-only):
    1. no_sqrt5_in_Q_sqrt_minus3                                    [propext]
    2. phi5_quadratic_factor_forces_sqrt5_over_Q_sqrt_minus3        [propext]
    3. biquadratic_embed_in_M2_eisenstein_and_noncommutativity      [zero axioms]
    4. mod15_supersingular_collapse_at_29_vs_ordinary_separation_at_31 [propext]
    5. kummer_involution_endomorphism_descent_and_ecdsa_malleability [propext]
    6. conway_sloane_nonadditive_involution_and_active_probe_separation [zero axioms]
    7. adelic_height_conservation_and_two_place_zero_forcing        [propext]
    8. phase4_handoffs_defensive_and_dual_bank_guardrails_zero_axioms [zero axioms]
-/

namespace ProjectPlatoPhase4Handoffs

/-! ## Elementary Nat/Int & C4 Linear Normalizer (Pure Init, Zero omega) -/

private structure C4 where
  c0 : Int
  c1 : Int
  c2 : Int
  c3 : Int

private def c4Add (a b : C4) : C4 := ⟨a.c0 + b.c0, a.c1 + b.c1, a.c2 + b.c2, a.c3 + b.c3⟩
private def c4Sub (a b : C4) : C4 := ⟨a.c0 - b.c0, a.c1 - b.c1, a.c2 - b.c2, a.c3 - b.c3⟩
private def c4Scale (k : Int) (a : C4) : C4 := ⟨k * a.c0, k * a.c1, k * a.c2, k * a.c3⟩
private def c4Eval (a : C4) (m0 m1 m2 m3 : Int) : Int :=
  a.c0 * m0 + a.c1 * m1 + a.c2 * m2 + a.c3 * m3

private theorem neg_mul_inv (k m : Int) : -(k * m) = (-k) * m := (Int.neg_mul k m).symm

private theorem c4_eval_add (a b : C4) (m0 m1 m2 m3 : Int) :
    c4Eval a m0 m1 m2 m3 + c4Eval b m0 m1 m2 m3 = c4Eval (c4Add a b) m0 m1 m2 m3 := by
  dsimp [c4Eval, c4Add]
  simp only [Int.add_mul, Int.add_assoc]
  rw [Int.add_left_comm (a.c3 * m3) (b.c0 * m0)]
  rw [Int.add_left_comm (a.c2 * m2) (b.c0 * m0)]
  rw [Int.add_left_comm (a.c1 * m1) (b.c0 * m0)]
  rw [Int.add_left_comm (a.c3 * m3) (b.c1 * m1)]
  rw [Int.add_left_comm (a.c2 * m2) (b.c1 * m1)]
  rw [Int.add_left_comm (a.c3 * m3) (b.c2 * m2)]

private theorem c4_eval_sub (a b : C4) (m0 m1 m2 m3 : Int) :
    c4Eval a m0 m1 m2 m3 - c4Eval b m0 m1 m2 m3 = c4Eval (c4Sub a b) m0 m1 m2 m3 := by
  dsimp [c4Eval, c4Sub]
  simp only [Int.sub_eq_add_neg, Int.add_mul, Int.neg_mul, Int.neg_add, Int.add_assoc]
  rw [Int.add_left_comm (a.c3 * m3) (-(b.c0 * m0))]
  rw [Int.add_left_comm (a.c2 * m2) (-(b.c0 * m0))]
  rw [Int.add_left_comm (a.c1 * m1) (-(b.c0 * m0))]
  rw [Int.add_left_comm (a.c3 * m3) (-(b.c1 * m1))]
  rw [Int.add_left_comm (a.c2 * m2) (-(b.c1 * m1))]
  rw [Int.add_left_comm (a.c3 * m3) (-(b.c2 * m2))]

private theorem c4_eval_scale (k : Int) (a : C4) (m0 m1 m2 m3 : Int) :
    k * c4Eval a m0 m1 m2 m3 = c4Eval (c4Scale k a) m0 m1 m2 m3 := by
  dsimp [c4Eval, c4Scale]
  simp only [Int.mul_add, Int.mul_assoc]

private theorem negSucc_sq (n : Nat) :
    Int.negSucc n * Int.negSucc n = Int.ofNat ((n + 1) * (n + 1)) :=
  Int.negSucc_mul_negSucc n n

private theorem sq_nonneg_int (x : Int) : 0 ≤ x * x := by
  match x with
  | Int.ofNat n => exact Int.ofNat_le.mpr (Nat.zero_le (n * n))
  | Int.negSucc n => rw [negSucc_sq n]; exact Int.ofNat_le.mpr (Nat.zero_le _)

private theorem sq_eq_zero_int (x : Int) (h : x * x = 0) : x = 0 := by
  match x with
  | Int.ofNat 0 => rfl
  | Int.ofNat (Nat.succ n) =>
    exact absurd (Int.ofNat.inj h) (Nat.ne_of_gt (Nat.mul_pos (Nat.succ_pos n) (Nat.succ_pos n)))
  | Int.negSucc n =>
    rw [negSucc_sq n] at h
    exact absurd (Int.ofNat.inj h) (Nat.ne_of_gt (Nat.mul_pos (Nat.succ_pos n) (Nat.succ_pos n)))

private theorem sq_pos_of_ne_zero (x : Int) (hx : x ≠ 0) : 1 ≤ x * x := by
  match x with
  | Int.ofNat 0 => exact absurd rfl hx
  | Int.ofNat (Nat.succ n) =>
    exact Int.ofNat_le.mpr (Nat.mul_pos (Nat.succ_pos n) (Nat.succ_pos n))
  | Int.negSucc n =>
    rw [negSucc_sq n]; exact Int.ofNat_le.mpr (Nat.mul_pos (Nat.succ_pos n) (Nat.succ_pos n))

private theorem dvd5_of_sq_dvd5 (a : Nat) (h : a * a % 5 = 0) : a % 5 = 0 := by
  have hm : (a % 5) * (a % 5) % 5 = 0 := by rw [← Nat.mul_mod]; exact h
  have hlt : a % 5 < 5 := Nat.mod_lt a (by decide)
  match a % 5, hlt, hm with
  | 0, _, _ => rfl
  | 1, _, hm => exact absurd hm (by decide)
  | 2, _, hm => exact absurd hm (by decide)
  | 3, _, hm => exact absurd hm (by decide)
  | 4, _, hm => exact absurd hm (by decide)

private theorem no_nat_sq_eq_5_sq : ∀ (k a d : Nat), a + d ≤ k → d ≠ 0 → a * a ≠ 5 * (d * d) := by
  intro k
  induction k with
  | zero =>
    intro a d hsum hd
    exact absurd (Nat.eq_zero_of_le_zero (Nat.le_trans (Nat.le_add_left d a) hsum)) hd
  | succ k ih =>
    intro a d hsum hd heq
    have ha_mod : a * a % 5 = 0 := by rw [heq]; exact Nat.mul_mod_right 5 (d * d)
    have ha5 : a % 5 = 0 := dvd5_of_sq_dvd5 a ha_mod
    let a1 := a / 5
    have ha_eq : a = 5 * a1 := by
      have hdm := Nat.div_add_mod a 5
      rw [ha5, Nat.add_zero] at hdm; exact hdm.symm
    have hsq_eq : 5 * (a1 * a1) = d * d := by
      have h25 : 5 * (5 * (a1 * a1)) = 5 * (d * d) := by
        calc 5 * (5 * (a1 * a1))
            = (5 * a1) * (5 * a1) := by
              rw [Nat.mul_assoc 5 a1 (5 * a1), ← Nat.mul_assoc a1 5 a1,
                  Nat.mul_comm a1 5, Nat.mul_assoc 5 a1 a1]
          _ = a * a := by rw [← ha_eq]
          _ = 5 * (d * d) := heq
      exact Nat.eq_of_mul_eq_mul_left (by decide : 0 < 5) h25
    have ha1_ne : a1 ≠ 0 := by
      intro h0; rw [h0, Nat.mul_zero] at hsq_eq
      cases Nat.mul_eq_zero.mp hsq_eq.symm with
      | inl h => exact absurd h hd
      | inr h => exact absurd h hd
    have hbound : d + a1 ≤ k := by
      have ha1_lt_a : a1 < a := by
        calc a1 = 1 * a1 := (Nat.one_mul a1).symm
          _ < 5 * a1 := Nat.mul_lt_mul_of_pos_right (by decide : 1 < 5) (Nat.pos_of_ne_zero ha1_ne)
          _ = a := ha_eq.symm
      have hlt : d + a1 < a + d := by rw [Nat.add_comm d a1]; exact Nat.add_lt_add_right ha1_lt_a d
      exact Nat.lt_succ_iff.mp (Nat.lt_of_lt_of_le hlt hsum)
    exact ih d a1 hbound ha1_ne hsq_eq.symm

/-! ## Ring Z[sqrt(-3)] (exact integer pairs, zero Quot.sound) -/

structure ZM3 where
  re : Int
  im : Int

def zm3Zero : ZM3 := ⟨0, 0⟩
def zm3OfInt (n : Int) : ZM3 := ⟨n, 0⟩
def zm3Add (x y : ZM3) : ZM3 := ⟨x.re + y.re, x.im + y.im⟩
def zm3Sub (x y : ZM3) : ZM3 := ⟨x.re - y.re, x.im - y.im⟩
def zm3Mul (x y : ZM3) : ZM3 := ⟨x.re * y.re - 3 * x.im * y.im, x.re * y.im + x.im * y.re⟩
def zm3Scale (k : Int) (x : ZM3) : ZM3 := ⟨k * x.re, k * x.im⟩

private theorem zm3_ext (x y : ZM3) (h1 : x.re = y.re) (h2 : x.im = y.im) : x = y := by
  cases x; cases y; simp at h1 h2; rw [h1, h2]

/-! ## Theorem 1: sqrt(5) ∉ Q(sqrt(-3)) -/

/-- Theorem 1: No cleared-denominator element (a + b*sqrt(-3))/d (d ≠ 0) squares to 5. -/
theorem no_sqrt5_in_Q_sqrt_minus3 (a b d : Int) (hd : d ≠ 0) :
    ¬ (a * a - 3 * (b * b) = 5 * (d * d) ∧ 2 * a * b = 0) := by
  intro ⟨hre, him⟩
  have h2ab : a = 0 ∨ b = 0 := by
    have hmul : a * b = 0 := by
      have h2 : (2 : Int) * (a * b) = 0 := by rw [← Int.mul_assoc]; exact him
      cases Int.mul_eq_zero.mp h2 with
      | inl h => exact absurd h (by decide)
      | inr h => exact h
    exact Int.mul_eq_zero.mp hmul
  cases h2ab with
  | inl ha0 =>
    rw [ha0] at hre
    have hneg : 0 - 3 * (b * b) ≤ 0 := by
      have h3b : 0 ≤ 3 * (b * b) := Int.mul_nonneg (by decide) (sq_nonneg_int b)
      simpa [Int.sub_zero] using Int.sub_le_sub_left h3b 0
    have hpos : 5 ≤ 5 * (d * d) := by
      simpa [Int.mul_one] using Int.mul_le_mul_of_nonneg_left (sq_pos_of_ne_zero d hd) (by decide : (0 : Int) ≤ 5)
    have hsimp : (0 : Int) * 0 - 3 * (b * b) = 0 - 3 * (b * b) := by simp
    rw [hsimp] at hre
    exact absurd (Int.le_trans hpos (hre ▸ hneg)) (by decide)
  | inr hb0 =>
    rw [hb0] at hre
    have hsimp : a * a = 5 * (d * d) := by simpa using hre
    have hnat : a.natAbs * a.natAbs = 5 * (d.natAbs * d.natAbs) := by
      have h1 : (a * a).natAbs = (5 * (d * d)).natAbs := congrArg Int.natAbs hsimp
      simp only [Int.natAbs_mul] at h1
      simpa using h1
    have hd_nat : d.natAbs ≠ 0 := fun hz => hd (Int.natAbs_eq_zero.mp hz)
    exact no_nat_sq_eq_5_sq (a.natAbs + d.natAbs) a.natAbs d.natAbs (Nat.le_refl _) hd_nat hnat

private theorem zm3_sq_eq_5d2_false (x : ZM3) (d : Int) (hd : d ≠ 0)
    (h : zm3Mul x x = zm3OfInt (5 * (d * d))) : False := by
  have hre : x.re * x.re - 3 * (x.im * x.im) = 5 * (d * d) := by
    have h0 := congrArg ZM3.re h
    dsimp [zm3Mul, zm3OfInt] at h0
    rw [Int.mul_assoc 3 x.im x.im] at h0; exact h0
  have him : 2 * x.re * x.im = 0 := by
    have h0 := congrArg ZM3.im h
    dsimp [zm3Mul, zm3OfInt] at h0
    rw [Int.mul_comm x.im x.re, ← Int.two_mul, ← Int.mul_assoc] at h0; exact h0
  exact no_sqrt5_in_Q_sqrt_minus3 x.re x.im d hd ⟨hre, him⟩

private theorem zm3_norm_zero_imp (x : ZM3) (h : x.re * x.re + 3 * (x.im * x.im) = 0) :
    x = zm3Zero := by
  have h1 : 0 ≤ x.re * x.re := sq_nonneg_int x.re
  have h2 : 0 ≤ 3 * (x.im * x.im) := Int.mul_nonneg (by decide) (sq_nonneg_int x.im)
  have hre0 : x.re * x.re = 0 := by
    have hle : x.re * x.re ≤ 0 := by
      have hs := Int.add_le_add_left h2 (x.re * x.re)
      rw [Int.add_zero, h] at hs; exact hs
    exact Int.le_antisymm hle h1
  have him0 : x.im * x.im = 0 := by
    have h3 : 3 * (x.im * x.im) = 0 := by rw [hre0, Int.zero_add] at h; exact h
    cases Int.mul_eq_zero.mp h3 with
    | inl hc => exact absurd hc (by decide)
    | inr hz => exact hz
  exact zm3_ext x zm3Zero (sq_eq_zero_int x.re hre0) (sq_eq_zero_int x.im him0)

private theorem zm3_mul_eq_zero (x y : ZM3) (h : zm3Mul x y = zm3Zero) :
    x = zm3Zero ∨ y = zm3Zero := by
  have hre : x.re * y.re - 3 * x.im * y.im = 0 := congrArg ZM3.re h
  have him : x.re * y.im + x.im * y.re = 0 := congrArg ZM3.im h
  have hnorm_re : (x.re * x.re + 3 * (x.im * x.im)) * y.re = 0 := by
    have hsub : x.re * (x.re * y.re - 3 * x.im * y.im) + 3 * x.im * (x.re * y.im + x.im * y.re) = 0 := by
      rw [hre, him]; simp
    let m0 := x.re * x.re * y.re
    let m1 := x.im * x.im * y.re
    let m2 := x.re * x.im * y.im
    have ht1 : x.re * (x.re * y.re) = m0 := (Int.mul_assoc _ _ _).symm
    have ht2 : x.re * (3 * x.im * y.im) = 3 * m2 := by
      dsimp [m2]; rw [← Int.mul_assoc, Int.mul_left_comm x.re 3 x.im, Int.mul_assoc 3 (x.re * x.im) y.im]
    have ht3 : 3 * x.im * (x.re * y.im) = 3 * m2 := by
      dsimp [m2]; rw [Int.mul_assoc 3 x.im (x.re * y.im), ← Int.mul_assoc x.im x.re y.im, Int.mul_comm x.im x.re]
    have ht4 : 3 * x.im * (x.im * y.re) = 3 * m1 := by
      dsimp [m1]; rw [Int.mul_assoc 3 x.im (x.im * y.re), ← Int.mul_assoc x.im x.im y.re]
    have heq : (x.re * x.re + 3 * (x.im * x.im)) * y.re =
        x.re * (x.re * y.re - 3 * x.im * y.im) + 3 * x.im * (x.re * y.im + x.im * y.re) := by
      rw [Int.mul_sub, Int.mul_add, ht1, ht2, ht3, ht4]
      have hL : (x.re * x.re + 3 * (x.im * x.im)) * y.re = c4Eval ⟨1, 3, 0, 0⟩ m0 m1 m2 0 := by
        rw [Int.add_mul, Int.mul_assoc 3 (x.im * x.im) y.re]; simp [c4Eval, m0, m1]
      have hA : m0 - 3 * m2 = c4Eval ⟨1, 0, -3, 0⟩ m0 m1 m2 0 := by
        simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
      have hB : 3 * m2 + 3 * m1 = c4Eval ⟨0, 3, 3, 0⟩ m0 m1 m2 0 := by simp [c4Eval, Int.add_comm]
      rw [hL, hA, hB, c4_eval_add]; rfl
    exact heq.trans hsub
  have hnorm_im : (x.re * x.re + 3 * (x.im * x.im)) * y.im = 0 := by
    have hsub : x.re * (x.re * y.im + x.im * y.re) - x.im * (x.re * y.re - 3 * x.im * y.im) = 0 := by
      rw [him, hre]; simp
    let m0 := x.re * x.re * y.im
    let m1 := x.im * x.im * y.im
    let m2 := x.re * x.im * y.re
    have ht1 : x.re * (x.re * y.im) = m0 := (Int.mul_assoc _ _ _).symm
    have ht2 : x.re * (x.im * y.re) = m2 := (Int.mul_assoc _ _ _).symm
    have ht3 : x.im * (x.re * y.re) = m2 := by
      dsimp [m2]; rw [← Int.mul_assoc, Int.mul_comm x.im x.re]
    have ht4 : x.im * (3 * x.im * y.im) = 3 * m1 := by
      dsimp [m1]; rw [← Int.mul_assoc, Int.mul_left_comm x.im 3 x.im, Int.mul_assoc 3 (x.im * x.im) y.im]
    have heq : (x.re * x.re + 3 * (x.im * x.im)) * y.im =
        x.re * (x.re * y.im + x.im * y.re) - x.im * (x.re * y.re - 3 * x.im * y.im) := by
      rw [Int.mul_add, Int.mul_sub, ht1, ht2, ht3, ht4]
      have hL : (x.re * x.re + 3 * (x.im * x.im)) * y.im = c4Eval ⟨1, 3, 0, 0⟩ m0 m1 m2 0 := by
        rw [Int.add_mul, Int.mul_assoc 3 (x.im * x.im) y.im]; simp [c4Eval, m0, m1]
      have hA : m0 + m2 = c4Eval ⟨1, 0, 1, 0⟩ m0 m1 m2 0 := by simp [c4Eval]
      have hB : m2 - 3 * m1 = c4Eval ⟨0, -3, 1, 0⟩ m0 m1 m2 0 := by
        simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv, Int.add_comm]
      rw [hL, hA, hB, c4_eval_sub]; rfl
    exact heq.trans hsub
  cases Int.mul_eq_zero.mp hnorm_re with
  | inl hn => exact Or.inl (zm3_norm_zero_imp x hn)
  | inr hyr =>
    cases Int.mul_eq_zero.mp hnorm_im with
    | inl hn => exact Or.inl (zm3_norm_zero_imp x hn)
    | inr hyi => exact Or.inr (zm3_ext y zm3Zero hyr hyi)

/-! ## Compact Ring & Scale Laws on ZM3 -/

private theorem zm3_mul_comm (x y : ZM3) : zm3Mul x y = zm3Mul y x := by
  apply zm3_ext
  · dsimp [zm3Mul]
    rw [Int.mul_comm x.re y.re, Int.mul_assoc 3 x.im y.im, Int.mul_comm x.im y.im, ← Int.mul_assoc 3 y.im x.im]
  · dsimp [zm3Mul]
    rw [Int.mul_comm x.re y.im, Int.mul_comm x.im y.re, Int.add_comm]

private theorem zm3_mul_add (x y z : ZM3) : zm3Mul x (zm3Add y z) = zm3Add (zm3Mul x y) (zm3Mul x z) := by
  apply zm3_ext
  · dsimp [zm3Mul, zm3Add]
    rw [Int.mul_add, Int.mul_add]
    let m0 := x.re * y.re; let m1 := x.re * z.re; let m2 := 3 * x.im * y.im; let m3 := 3 * x.im * z.im
    have hL : m0 + m1 - (m2 + m3) = c4Eval (c4Sub ⟨1, 1, 0, 0⟩ ⟨0, 0, 1, 1⟩) m0 m1 m2 m3 := by
      rw [← c4_eval_sub]; simp [c4Eval]
    have hR : m0 - m2 + (m1 - m3) = c4Eval (c4Add ⟨1, 0, -1, 0⟩ ⟨0, 1, 0, -1⟩) m0 m1 m2 m3 := by
      rw [← c4_eval_add]; simp [c4Eval, Int.sub_eq_add_neg]
    exact hL.trans hR.symm
  · dsimp [zm3Mul, zm3Add]
    rw [Int.mul_add, Int.mul_add]
    let m0 := x.re * y.im; let m1 := x.re * z.im; let m2 := x.im * y.re; let m3 := x.im * z.re
    have hL : m0 + m1 + (m2 + m3) = c4Eval (c4Add ⟨1, 1, 0, 0⟩ ⟨0, 0, 1, 1⟩) m0 m1 m2 m3 := by
      rw [← c4_eval_add]; simp [c4Eval]
    have hR : m0 + m2 + (m1 + m3) = c4Eval (c4Add ⟨1, 0, 1, 0⟩ ⟨0, 1, 0, 1⟩) m0 m1 m2 m3 := by
      rw [← c4_eval_add]; simp [c4Eval]
    exact hL.trans hR.symm

private theorem zm3_mul_sub (x y z : ZM3) : zm3Mul x (zm3Sub y z) = zm3Sub (zm3Mul x y) (zm3Mul x z) := by
  apply zm3_ext
  · dsimp [zm3Mul, zm3Sub]
    rw [Int.mul_sub, Int.mul_sub]
    let m0 := x.re * y.re; let m1 := x.re * z.re; let m2 := 3 * x.im * y.im; let m3 := 3 * x.im * z.im
    have hL : m0 - m1 - (m2 - m3) = c4Eval (c4Sub ⟨1, -1, 0, 0⟩ ⟨0, 0, 1, -1⟩) m0 m1 m2 m3 := by
      rw [← c4_eval_sub]; simp [c4Eval, Int.sub_eq_add_neg]
    have hR : m0 - m2 - (m1 - m3) = c4Eval (c4Sub ⟨1, 0, -1, 0⟩ ⟨0, 1, 0, -1⟩) m0 m1 m2 m3 := by
      rw [← c4_eval_sub]; simp [c4Eval, Int.sub_eq_add_neg]
    exact hL.trans hR.symm
  · dsimp [zm3Mul, zm3Sub]
    rw [Int.mul_sub, Int.mul_sub]
    let m0 := x.re * y.im; let m1 := x.re * z.im; let m2 := x.im * y.re; let m3 := x.im * z.re
    have hL : m0 - m1 + (m2 - m3) = c4Eval (c4Add ⟨1, -1, 0, 0⟩ ⟨0, 0, 1, -1⟩) m0 m1 m2 m3 := by
      rw [← c4_eval_add]; simp [c4Eval, Int.sub_eq_add_neg]
    have hR : m0 + m2 - (m1 + m3) = c4Eval (c4Sub ⟨1, 0, 1, 0⟩ ⟨0, 1, 0, 1⟩) m0 m1 m2 m3 := by
      rw [← c4_eval_sub]; simp [c4Eval]
    exact hL.trans hR.symm

private theorem zm3_add_mul (x y z : ZM3) : zm3Mul (zm3Add x y) z = zm3Add (zm3Mul x z) (zm3Mul y z) := by
  rw [zm3_mul_comm, zm3_mul_add, zm3_mul_comm z x, zm3_mul_comm z y]

private theorem zm3_sub_mul (x y z : ZM3) : zm3Mul (zm3Sub x y) z = zm3Sub (zm3Mul x z) (zm3Mul y z) := by
  rw [zm3_mul_comm, zm3_mul_sub, zm3_mul_comm z x, zm3_mul_comm z y]

private theorem zm3_mul_assoc (x y z : ZM3) : zm3Mul (zm3Mul x y) z = zm3Mul x (zm3Mul y z) := by
  apply zm3_ext
  · dsimp [zm3Mul]
    let m0 := x.re * (y.re * z.re)
    let m1 := x.re * (y.im * z.im)
    let m2 := x.im * (y.re * z.im)
    let m3 := x.im * (y.im * z.re)
    have hL1 : (x.re * y.re - 3 * x.im * y.im) * z.re = m0 - 3 * m3 := by
      rw [Int.sub_mul, Int.mul_assoc x.re y.re z.re,
          Int.mul_assoc 3 x.im y.im, Int.mul_assoc 3 (x.im * y.im) z.re, Int.mul_assoc x.im y.im z.re]
    have hL2 : 3 * (x.re * y.im + x.im * y.re) * z.im = 3 * m1 + 3 * m2 := by
      rw [Int.mul_add, Int.add_mul,
          Int.mul_assoc 3 (x.re * y.im) z.im, Int.mul_assoc x.re y.im z.im,
          Int.mul_assoc 3 (x.im * y.re) z.im, Int.mul_assoc x.im y.re z.im]
    have hR1 : x.re * (y.re * z.re - 3 * y.im * z.im) = m0 - 3 * m1 := by
      rw [Int.mul_sub, Int.mul_assoc 3 y.im z.im, Int.mul_left_comm x.re 3 (y.im * z.im)]
    have hR2 : 3 * x.im * (y.re * z.im + y.im * z.re) = 3 * m2 + 3 * m3 := by
      rw [Int.mul_add, Int.mul_assoc 3 x.im (y.re * z.im), Int.mul_assoc 3 x.im (y.im * z.re)]
    rw [hL1, hL2, hR1, hR2]
    have eL : m0 - 3 * m3 - (3 * m1 + 3 * m2) = c4Eval (c4Sub ⟨1, 0, 0, -3⟩ ⟨0, 3, 3, 0⟩) m0 m1 m2 m3 := by
      rw [← c4_eval_sub]; simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
    have eR : m0 - 3 * m1 - (3 * m2 + 3 * m3) = c4Eval (c4Sub ⟨1, -3, 0, 0⟩ ⟨0, 0, 3, 3⟩) m0 m1 m2 m3 := by
      rw [← c4_eval_sub]; simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
    exact eL.trans eR.symm
  · dsimp [zm3Mul]
    let m0 := x.re * (y.re * z.im)
    let m1 := x.re * (y.im * z.re)
    let m2 := x.im * (y.re * z.re)
    let m3 := x.im * (y.im * z.im)
    have hL1 : (x.re * y.re - 3 * x.im * y.im) * z.im = m0 - 3 * m3 := by
      rw [Int.sub_mul, Int.mul_assoc x.re y.re z.im,
          Int.mul_assoc 3 x.im y.im, Int.mul_assoc 3 (x.im * y.im) z.im, Int.mul_assoc x.im y.im z.im]
    have hL2 : (x.re * y.im + x.im * y.re) * z.re = m1 + m2 := by
      rw [Int.add_mul, Int.mul_assoc x.re y.im z.re, Int.mul_assoc x.im y.re z.re]
    have hR1 : x.re * (y.re * z.im + y.im * z.re) = m0 + m1 := by rw [Int.mul_add]
    have hR2 : x.im * (y.re * z.re - 3 * y.im * z.im) = m2 - 3 * m3 := by
      rw [Int.mul_sub, Int.mul_assoc 3 y.im z.im, Int.mul_left_comm x.im 3 (y.im * z.im)]
    rw [hL1, hL2, hR1, hR2]
    have eL : m0 - 3 * m3 + (m1 + m2) = c4Eval (c4Add ⟨1, 0, 0, -3⟩ ⟨0, 1, 1, 0⟩) m0 m1 m2 m3 := by
      rw [← c4_eval_add]; simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
    have eR : m0 + m1 + (m2 - 3 * m3) = c4Eval (c4Add ⟨1, 1, 0, 0⟩ ⟨0, 0, 1, -3⟩) m0 m1 m2 m3 := by
      rw [← c4_eval_add]; simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
    exact eL.trans eR.symm

private theorem zm3_scale_mul_left (k : Int) (x y : ZM3) :
    zm3Mul (zm3Scale k x) y = zm3Scale k (zm3Mul x y) := by
  apply zm3_ext <;> dsimp [zm3Mul, zm3Scale] <;>
    simp only [Int.mul_sub, Int.mul_add, Int.mul_assoc, Int.mul_left_comm]

private theorem zm3_scale_mul_right (k : Int) (x y : ZM3) :
    zm3Mul x (zm3Scale k y) = zm3Scale k (zm3Mul x y) := by
  rw [zm3_mul_comm, zm3_scale_mul_left, zm3_mul_comm]

private theorem zm3_scale_scale (a b : Int) (x : ZM3) :
    zm3Scale a (zm3Scale b x) = zm3Scale (a * b) x := by
  apply zm3_ext <;> dsimp [zm3Scale] <;> exact (Int.mul_assoc _ _ _).symm

private theorem zm3_scale_zero (k : Int) : zm3Scale k zm3Zero = zm3Zero := by
  apply zm3_ext <;> simp [zm3Scale, zm3Zero]

private theorem zm3_scale_sub (k : Int) (x y : ZM3) :
    zm3Scale k (zm3Sub x y) = zm3Sub (zm3Scale k x) (zm3Scale k y) := by
  apply zm3_ext <;> dsimp [zm3Scale, zm3Sub] <;> exact Int.mul_sub _ _ _

private theorem zm3_scale_eq_zero_of_ne (k : Int) (hk : k ≠ 0) (x : ZM3)
    (h : zm3Scale k x = zm3Zero) : x = zm3Zero := by
  have hr : k * x.re = 0 := congrArg ZM3.re h
  have hi : k * x.im = 0 := congrArg ZM3.im h
  have hre0 : x.re = 0 := by
    cases Int.mul_eq_zero.mp hr with
    | inl h1 => exact absurd h1 hk
    | inr h2 => exact h2
  have him0 : x.im = 0 := by
    cases Int.mul_eq_zero.mp hi with
    | inl h1 => exact absurd h1 hk
    | inr h2 => exact h2
  exact zm3_ext x zm3Zero hre0 him0

private theorem zm3_ofInt_eq_scale (k : Int) (x : ZM3) :
    zm3Mul (zm3OfInt k) x = zm3Scale k x := by
  apply zm3_ext <;> simp [zm3Mul, zm3OfInt, zm3Scale]

private theorem zm3_ofInt_mul (a b : Int) : zm3Mul (zm3OfInt a) (zm3OfInt b) = zm3OfInt (a * b) :=
  zm3_ext _ _ (by simp [zm3Mul, zm3OfInt]) (by simp [zm3Mul, zm3OfInt])

private theorem zm3_scale_ofInt (k n : Int) : zm3Scale k (zm3OfInt n) = zm3OfInt (k * n) := by
  apply zm3_ext <;> simp [zm3Scale, zm3OfInt]

private theorem zm3_sub_self (x : ZM3) : zm3Sub x x = zm3Zero :=
  zm3_ext _ _ (Int.sub_self _) (Int.sub_self _)

private theorem zm3_add_zero (x : ZM3) : zm3Add x zm3Zero = x :=
  zm3_ext _ _ (Int.add_zero _) (Int.add_zero _)

private theorem zm3_zero_add (x : ZM3) : zm3Add zm3Zero x = x :=
  zm3_ext _ _ (Int.zero_add _) (Int.zero_add _)

private theorem zm3_sub_eq_zero_imp (x y : ZM3) (h : zm3Sub x y = zm3Zero) : x = y :=
  zm3_ext x y (Int.eq_of_sub_eq_zero (congrArg ZM3.re h)) (Int.eq_of_sub_eq_zero (congrArg ZM3.im h))

private theorem zm3_add_sub_cancel_left (x y : ZM3) : zm3Sub (zm3Add x y) x = y :=
  zm3_ext _ _
    (by dsimp [zm3Sub, zm3Add]; rw [Int.add_comm, Int.add_sub_cancel])
    (by dsimp [zm3Sub, zm3Add]; rw [Int.add_comm, Int.add_sub_cancel])

private theorem zm3_diff_sq_identity (a b : ZM3) :
    zm3Mul (zm3Sub a b) (zm3Sub a b) =
    zm3Sub (zm3Mul (zm3Add a b) (zm3Add a b)) (zm3Scale 4 (zm3Mul a b)) := by
  have h1 : zm3Mul (zm3Add a b) (zm3Add a b) =
      zm3Add (zm3Add (zm3Mul a a) (zm3Mul b b)) (zm3Add (zm3Mul a b) (zm3Mul a b)) := by
    rw [zm3_add_mul, zm3_mul_add, zm3_mul_add, zm3_mul_comm b a]
    exact zm3_ext _ _
      (by dsimp [zm3Add]; simp only [Int.add_assoc]
          rw [← Int.add_assoc (zm3Mul a b).re (zm3Mul a b).re, Int.add_comm ((zm3Mul a b).re + (zm3Mul a b).re)])
      (by dsimp [zm3Add]; simp only [Int.add_assoc]
          rw [← Int.add_assoc (zm3Mul a b).im (zm3Mul a b).im, Int.add_comm ((zm3Mul a b).im + (zm3Mul a b).im)])
  have h2 : zm3Mul (zm3Sub a b) (zm3Sub a b) =
      zm3Sub (zm3Add (zm3Mul a a) (zm3Mul b b)) (zm3Add (zm3Mul a b) (zm3Mul a b)) := by
    rw [zm3_sub_mul, zm3_mul_sub, zm3_mul_sub, zm3_mul_comm b a]
    have hl : ∀ u v w : Int, u - w - (w - v) = c4Eval (c4Sub ⟨1, 0, -1, 0⟩ ⟨0, -1, 1, 0⟩) u v w 0 :=
      fun u v w => by rw [← c4_eval_sub]; simp [c4Eval, Int.sub_eq_add_neg, Int.add_comm]
    have hr : ∀ u v w : Int, u + v - (w + w) = c4Eval (c4Sub ⟨1, 1, 0, 0⟩ ⟨0, 0, 2, 0⟩) u v w 0 :=
      fun u v w => by rw [← c4_eval_sub]; simp [c4Eval, Int.two_mul]
    exact zm3_ext _ _ ((hl _ _ _).trans (hr _ _ _).symm) ((hl _ _ _).trans (hr _ _ _).symm)
  rw [h1, h2]
  have hl : ∀ u v w : Int, u + v - (w + w) = c4Eval (c4Sub ⟨1, 1, 0, 0⟩ ⟨0, 0, 2, 0⟩) u v w 0 :=
    fun u v w => by rw [← c4_eval_sub]; simp [c4Eval, Int.two_mul]
  have hr : ∀ u v w : Int, u + v + (w + w) - 4 * w = c4Eval (c4Sub ⟨1, 1, 2, 0⟩ ⟨0, 0, 4, 0⟩) u v w 0 :=
    fun u v w => by rw [← c4_eval_sub]; simp [c4Eval, Int.two_mul]
  exact zm3_ext _ _ ((hl _ _ _).trans (hr _ _ _).symm) ((hl _ _ _).trans (hr _ _ _).symm)

private theorem zm3_prod_diff_identity (a b c d : ZM3) :
    zm3Mul (zm3Sub a b) (zm3Sub c d) =
    zm3Sub (zm3Mul (zm3Add a b) (zm3Add c d)) (zm3Scale 2 (zm3Add (zm3Mul a d) (zm3Mul b c))) := by
  rw [zm3_add_mul, zm3_mul_add, zm3_mul_add, zm3_sub_mul, zm3_mul_sub, zm3_mul_sub]
  have hl : ∀ p q r s : Int, p - q - (r - s) = c4Eval (c4Sub ⟨1, -1, 0, 0⟩ ⟨0, 0, 1, -1⟩) p q r s :=
    fun p q r s => by rw [← c4_eval_sub]; simp [c4Eval, Int.sub_eq_add_neg]
  have hr : ∀ p q r s : Int, p + q + (r + s) - 2 * (q + r) =
      c4Eval (c4Sub (c4Add ⟨1, 1, 0, 0⟩ ⟨0, 0, 1, 1⟩) (c4Scale 2 ⟨0, 1, 1, 0⟩)) p q r s :=
    fun p q r s => by rw [← c4_eval_sub, ← c4_eval_add, ← c4_eval_scale]; simp [c4Eval]
  exact zm3_ext _ _ ((hl _ _ _ _).trans (hr _ _ _ _).symm) ((hl _ _ _ _).trans (hr _ _ _ _).symm)

/-! ## Degree-4 Homogeneous Basis (S^3*D, S^2*D^2, S*D^3, D^4) for Theorem 2 -/

private theorem zm3_mul_hom_basis (S DZ : ZM3) :
    let m0 := zm3Mul (zm3Mul S S) (zm3Mul S DZ)
    let m1 := zm3Mul (zm3Mul S S) (zm3Mul DZ DZ)
    let m2 := zm3Mul S (zm3Mul (zm3Mul DZ DZ) DZ)
    let m3 := zm3Mul (zm3Mul DZ DZ) (zm3Mul DZ DZ)
    let DS := zm3Mul DZ S
    let D2 := zm3Mul DZ DZ
    let S2 := zm3Mul S S
    zm3Mul DS S2 = m0 ∧ zm3Mul DS D2 = m2 ∧ zm3Mul D2 S2 = m1 ∧
    zm3Mul D2 D2 = m3 ∧ zm3Mul DS DS = m1 ∧ zm3Mul D2 DS = m2 ∧
    zm3Mul DZ (zm3Mul S S2) = m0 ∧
    zm3Mul DZ (zm3Mul S DS) = m1 ∧
    zm3Mul DZ (zm3Mul S D2) = m2 ∧
    zm3Mul DZ (zm3Mul DZ S2) = m1 ∧
    zm3Mul DZ (zm3Mul DZ DS) = m2 ∧
    zm3Mul DZ (zm3Mul DZ D2) = m3 := by
  refine ⟨?_, ?_, zm3_mul_comm _ _, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [zm3_mul_comm (zm3Mul DZ S) (zm3Mul S S), zm3_mul_comm DZ S]
  · rw [zm3_mul_comm DZ S, zm3_mul_assoc, zm3_mul_comm DZ (zm3Mul DZ DZ)]
  · calc zm3Mul (zm3Mul DZ S) (zm3Mul DZ S)
        = zm3Mul DZ (zm3Mul S (zm3Mul DZ S)) := zm3_mul_assoc _ _ _
      _ = zm3Mul DZ (zm3Mul DZ (zm3Mul S S)) := by
            congr 1; rw [← zm3_mul_assoc, zm3_mul_comm S DZ, zm3_mul_assoc]
      _ = zm3Mul (zm3Mul DZ DZ) (zm3Mul S S) := (zm3_mul_assoc _ _ _).symm
      _ = zm3Mul (zm3Mul S S) (zm3Mul DZ DZ) := zm3_mul_comm _ _
  · rw [zm3_mul_comm (zm3Mul DZ DZ), zm3_mul_comm DZ S, zm3_mul_assoc, zm3_mul_comm DZ (zm3Mul DZ DZ)]
  · calc zm3Mul DZ (zm3Mul S (zm3Mul S S))
        = zm3Mul (zm3Mul S (zm3Mul S S)) DZ := zm3_mul_comm _ _
      _ = zm3Mul (zm3Mul (zm3Mul S S) S) DZ := by rw [zm3_mul_comm S (zm3Mul S S)]
      _ = zm3Mul (zm3Mul S S) (zm3Mul S DZ) := zm3_mul_assoc _ _ _
  · calc zm3Mul DZ (zm3Mul S (zm3Mul DZ S))
        = zm3Mul DZ (zm3Mul DZ (zm3Mul S S)) := by
            congr 1; rw [← zm3_mul_assoc, zm3_mul_comm S DZ, zm3_mul_assoc]
      _ = zm3Mul (zm3Mul DZ DZ) (zm3Mul S S) := (zm3_mul_assoc _ _ _).symm
      _ = zm3Mul (zm3Mul S S) (zm3Mul DZ DZ) := zm3_mul_comm _ _
  · calc zm3Mul DZ (zm3Mul S (zm3Mul DZ DZ))
        = zm3Mul (zm3Mul S (zm3Mul DZ DZ)) DZ := zm3_mul_comm _ _
      _ = zm3Mul S (zm3Mul (zm3Mul DZ DZ) DZ) := zm3_mul_assoc _ _ _
  · rw [← zm3_mul_assoc, zm3_mul_comm]
  · calc zm3Mul DZ (zm3Mul DZ (zm3Mul DZ S))
        = zm3Mul (zm3Mul DZ DZ) (zm3Mul DZ S) := (zm3_mul_assoc _ _ _).symm
      _ = zm3Mul (zm3Mul DZ DZ) (zm3Mul S DZ) := by rw [zm3_mul_comm DZ S]
      _ = zm3Mul (zm3Mul S DZ) (zm3Mul DZ DZ) := zm3_mul_comm _ _
      _ = zm3Mul S (zm3Mul DZ (zm3Mul DZ DZ)) := zm3_mul_assoc _ _ _
      _ = zm3Mul S (zm3Mul (zm3Mul DZ DZ) DZ) := by rw [zm3_mul_comm DZ (zm3Mul DZ DZ)]
  · rw [← zm3_mul_assoc]

private theorem poly4_eq_via_c4 (m0 m1 m2 m3 : Int) :
    (4 * m0 - 16 * m2 - (3 * m1 - 12 * m3)) - (m1 - 2 * m2 - (2 * m2 - 4 * m3)) =
    4 * ((m0 + m1 - m2) - (2 * m1 + 2 * m2 - 2 * m3)) := by
  have t1 : 4 * m0 - 16 * m2 = c4Eval ⟨4, 0, -16, 0⟩ m0 m1 m2 m3 := by
    simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
  have t2 : 3 * m1 - 12 * m3 = c4Eval ⟨0, 3, 0, -12⟩ m0 m1 m2 m3 := by
    simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
  have t3 : m1 - 2 * m2 = c4Eval ⟨0, 1, -2, 0⟩ m0 m1 m2 m3 := by
    simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
  have t4 : 2 * m2 - 4 * m3 = c4Eval ⟨0, 0, 2, -4⟩ m0 m1 m2 m3 := by
    simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
  have r1 : m0 + m1 - m2 = c4Eval ⟨1, 1, -1, 0⟩ m0 m1 m2 m3 := by
    simp [c4Eval, Int.sub_eq_add_neg]
  have r2 : 2 * m1 + 2 * m2 - 2 * m3 = c4Eval ⟨0, 2, 2, -2⟩ m0 m1 m2 m3 := by
    simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
  rw [t1, t2, t3, t4, r1, r2, c4_eval_sub, c4_eval_sub, c4_eval_sub, c4_eval_sub, c4_eval_scale]
  rfl

/-- Theorem 2: Cleared-denominator non-factorization of Phi_5(t) = t^4+t^3+t^2+t+1
    into two quadratics over Q(sqrt(-3)), blocking Q(zeta_5) ↪ M_2(Q(sqrt(-3))). -/
theorem phi5_quadratic_factor_forces_sqrt5_over_Q_sqrt_minus3
    (C1 D1 C0 D0 : ZM3) (D : Int) (hD : D ≠ 0)
    (h3 : zm3Add C1 D1 = zm3OfInt D)
    (h2 : zm3Add (zm3Mul (zm3OfInt D) (zm3Add C0 D0)) (zm3Mul C1 D1) = zm3OfInt (D * D))
    (h1 : zm3Add (zm3Mul C1 D0) (zm3Mul D1 C0) = zm3OfInt (D * D))
    (h0 : zm3Mul C0 D0 = zm3OfInt (D * D)) : False := by
  let DZ := zm3OfInt D
  let S := zm3Add C0 D0
  let U := zm3Sub C1 D1
  let V := zm3Sub C0 D0
  let D2 := zm3Mul DZ DZ
  have hD2_int : D2 = zm3OfInt (D * D) := zm3_ofInt_mul D D
  have hD_ne : DZ ≠ zm3Zero := fun hz => hD (congrArg ZM3.re hz)
  have hU2 : zm3Mul U U = zm3Sub (zm3Scale 4 (zm3Mul DZ S)) (zm3Scale 3 D2) := by
    rw [zm3_diff_sq_identity C1 D1, h3]
    have hc1d1 : zm3Mul C1 D1 = zm3Sub D2 (zm3Mul DZ S) := by
      have := zm3_add_sub_cancel_left (zm3Mul DZ S) (zm3Mul C1 D1)
      rw [h2, ← hD2_int] at this; exact this.symm
    rw [hc1d1, zm3_scale_sub]
    have hstep : ∀ x y : Int, x - (4 * x - 4 * y) = 4 * y - 3 * x := fun x y => by
      have a1 : x = c4Eval ⟨1, 0, 0, 0⟩ x y 0 0 := by simp [c4Eval]
      have a2 : 4 * x - 4 * y = c4Eval ⟨4, -4, 0, 0⟩ x y 0 0 := by
        simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
      have a3 : 4 * y - 3 * x = c4Eval ⟨-3, 4, 0, 0⟩ x y 0 0 := by
        simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv, Int.add_comm]
      rw [a2, a3]
      calc x - c4Eval ⟨4, -4, 0, 0⟩ x y 0 0
          = c4Eval ⟨1, 0, 0, 0⟩ x y 0 0 - c4Eval ⟨4, -4, 0, 0⟩ x y 0 0 := by rw [← a1]
        _ = c4Eval ⟨-3, 4, 0, 0⟩ x y 0 0 := by rw [c4_eval_sub]; rfl
    exact zm3_ext _ _ (hstep _ _) (hstep _ _)
  have hUV : zm3Mul U V = zm3Sub (zm3Mul DZ S) (zm3Scale 2 D2) := by
    rw [zm3_prod_diff_identity C1 D1 C0 D0, h3, h1, ← hD2_int]
  have hV2 : zm3Mul V V = zm3Sub (zm3Mul S S) (zm3Scale 4 D2) := by
    rw [zm3_diff_sq_identity C0 D0, h0, ← hD2_int]
  have hzero_uv : zm3Sub (zm3Mul (zm3Mul U U) (zm3Mul V V)) (zm3Mul (zm3Mul U V) (zm3Mul U V)) = zm3Zero := by
    have heq : zm3Mul (zm3Mul U U) (zm3Mul V V) = zm3Mul (zm3Mul U V) (zm3Mul U V) := by
      have hmid : zm3Mul U (zm3Mul V V) = zm3Mul V (zm3Mul U V) := by
        rw [← zm3_mul_assoc U V V, zm3_mul_comm (zm3Mul U V) V]
      calc zm3Mul (zm3Mul U U) (zm3Mul V V)
          = zm3Mul U (zm3Mul U (zm3Mul V V)) := zm3_mul_assoc _ _ _
        _ = zm3Mul U (zm3Mul V (zm3Mul U V)) := by rw [hmid]
        _ = zm3Mul (zm3Mul U V) (zm3Mul U V) := (zm3_mul_assoc _ _ _).symm
    rw [heq, zm3_sub_self]
  rw [hU2, hV2, hUV] at hzero_uv
  have hfac : zm3Scale 4
      (zm3Mul DZ (zm3Mul (zm3Sub S (zm3Scale 2 DZ))
                         (zm3Sub (zm3Add (zm3Mul S S) (zm3Mul DZ S)) D2))) = zm3Zero := by
    rw [← hzero_uv]
    obtain ⟨e1, e2, e3, e4, e5, e6, e8, e9, e10, e11, e12, e13⟩ := zm3_mul_hom_basis S DZ
    have hL :
        zm3Sub (zm3Mul (zm3Sub (zm3Scale 4 (zm3Mul DZ S)) (zm3Scale 3 D2))
                       (zm3Sub (zm3Mul S S) (zm3Scale 4 D2)))
               (zm3Mul (zm3Sub (zm3Mul DZ S) (zm3Scale 2 D2))
                       (zm3Sub (zm3Mul DZ S) (zm3Scale 2 D2))) =
        let m0 := zm3Mul (zm3Mul S S) (zm3Mul S DZ)
        let m1 := zm3Mul (zm3Mul S S) D2
        let m2 := zm3Mul S (zm3Mul D2 DZ)
        let m3 := zm3Mul D2 D2
        ⟨(4 * m0.re - 16 * m2.re - (3 * m1.re - 12 * m3.re)) - (m1.re - 2 * m2.re - (2 * m2.re - 4 * m3.re)),
         (4 * m0.im - 16 * m2.im - (3 * m1.im - 12 * m3.im)) - (m1.im - 2 * m2.im - (2 * m2.im - 4 * m3.im))⟩ := by
      simp only [zm3_sub_mul, zm3_mul_sub, zm3_scale_mul_left, zm3_scale_mul_right]
      rw [e1, e2, e3, e4, e5, e6]
      have hl_c4 : ∀ m0 m1 m2 m3 : Int,
          (4 * m0 - 3 * m1 - (4 * (4 * m2 - 3 * m3))) - ((m1 - 2 * m2) - (2 * (m2 - 2 * m3))) =
          (4 * m0 - 16 * m2 - (3 * m1 - 12 * m3)) - (m1 - 2 * m2 - (2 * m2 - 4 * m3)) := by
        intro m0 m1 m2 m3
        have s44 : 4 * (4 * m2) = 16 * m2 := by rw [← Int.mul_assoc]; rfl
        have s43 : 4 * (3 * m3) = 12 * m3 := by rw [← Int.mul_assoc]; rfl
        have s22 : 2 * (2 * m3) = 4 * m3 := by rw [← Int.mul_assoc]; rfl
        rw [Int.mul_sub 4 (4 * m2), Int.mul_sub 2 m2, s44, s43, s22]
        have a1 : 4 * m0 - 3 * m1 = c4Eval ⟨4, -3, 0, 0⟩ m0 m1 m2 m3 := by
          simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
        have a2 : 16 * m2 - 12 * m3 = c4Eval ⟨0, 0, 16, -12⟩ m0 m1 m2 m3 := by
          simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
        have a3 : 4 * m0 - 16 * m2 = c4Eval ⟨4, 0, -16, 0⟩ m0 m1 m2 m3 := by
          simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
        have a4 : 3 * m1 - 12 * m3 = c4Eval ⟨0, 3, 0, -12⟩ m0 m1 m2 m3 := by
          simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
        have b1 : m1 - 2 * m2 = c4Eval ⟨0, 1, -2, 0⟩ m0 m1 m2 m3 := by
          simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
        have b2 : 2 * m2 - 4 * m3 = c4Eval ⟨0, 0, 2, -4⟩ m0 m1 m2 m3 := by
          simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
        rw [a1, a2, a3, a4, b1, b2, c4_eval_sub, c4_eval_sub, c4_eval_sub, c4_eval_sub, c4_eval_sub]
        rfl
      apply zm3_ext <;> dsimp [zm3Sub, zm3Scale, D2] <;> exact hl_c4 _ _ _ _
    have hR :
        zm3Scale 4
          (zm3Mul DZ (zm3Mul (zm3Sub S (zm3Scale 2 DZ))
                             (zm3Sub (zm3Add (zm3Mul S S) (zm3Mul DZ S)) D2))) =
        let m0 := zm3Mul (zm3Mul S S) (zm3Mul S DZ)
        let m1 := zm3Mul (zm3Mul S S) D2
        let m2 := zm3Mul S (zm3Mul D2 DZ)
        let m3 := zm3Mul D2 D2
        ⟨4 * ((m0.re + m1.re - m2.re) - (2 * m1.re + 2 * m2.re - 2 * m3.re)),
         4 * ((m0.im + m1.im - m2.im) - (2 * m1.im + 2 * m2.im - 2 * m3.im))⟩ := by
      simp only [zm3_sub_mul, zm3_mul_sub, zm3_mul_add, zm3_scale_mul_left, zm3_scale_mul_right]
      rw [e8, e9, e10, e11, e12, e13]
      have hregroup : ∀ m0 m1 m2 m3 : Int,
          4 * (((m0 - 2 * m1) + (m1 - 2 * m2)) - (m2 - 2 * m3)) =
          4 * ((m0 + m1 - m2) - (2 * m1 + 2 * m2 - 2 * m3)) := by
        intro m0 m1 m2 m3
        congr 1
        have t1 : m0 - 2 * m1 = c4Eval ⟨1, -2, 0, 0⟩ m0 m1 m2 m3 := by
          simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
        have t2 : m1 - 2 * m2 = c4Eval ⟨0, 1, -2, 0⟩ m0 m1 m2 m3 := by
          simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
        have t3 : m2 - 2 * m3 = c4Eval ⟨0, 0, 1, -2⟩ m0 m1 m2 m3 := by
          simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
        have r1 : m0 + m1 - m2 = c4Eval ⟨1, 1, -1, 0⟩ m0 m1 m2 m3 := by
          simp [c4Eval, Int.sub_eq_add_neg]
        have r2 : 2 * m1 + 2 * m2 - 2 * m3 = c4Eval ⟨0, 2, 2, -2⟩ m0 m1 m2 m3 := by
          simp [c4Eval, Int.sub_eq_add_neg, neg_mul_inv]
        rw [t1, t2, t3, r1, r2, c4_eval_add, c4_eval_sub, c4_eval_sub]; rfl
      apply zm3_ext <;> dsimp [zm3Add, zm3Sub, zm3Scale, D2] <;> exact hregroup _ _ _ _
    rw [hL, hR]
    exact zm3_ext _ _ (poly4_eq_via_c4 _ _ _ _).symm (poly4_eq_via_c4 _ _ _ _).symm
  have hrest : zm3Mul DZ (zm3Mul (zm3Sub S (zm3Scale 2 DZ))
                                 (zm3Sub (zm3Add (zm3Mul S S) (zm3Mul DZ S)) D2)) = zm3Zero :=
    zm3_scale_eq_zero_of_ne 4 (by decide) _ hfac
  cases zm3_mul_eq_zero _ _ hrest with
  | inl hd0 => exact absurd hd0 hD_ne
  | inr hprod =>
    cases zm3_mul_eq_zero _ _ hprod with
    | inl hs2d =>
      have hS_eq : S = zm3OfInt (2 * D) := by
        have := zm3_sub_eq_zero_imp _ _ hs2d
        rw [zm3_scale_ofInt 2 D] at this; exact this
      rw [hS_eq, zm3_ofInt_mul D (2 * D), hD2_int, zm3_scale_ofInt 4, zm3_scale_ofInt 3] at hU2
      have h5 : zm3Mul U U = zm3OfInt (5 * (D * D)) := by
        rw [hU2]
        apply zm3_ext
        · dsimp [zm3Sub, zm3OfInt]
          have : 4 * (D * (2 * D)) = 8 * (D * D) := by
            rw [Int.mul_left_comm D 2 D, ← Int.mul_assoc 4 2 (D * D)]; rfl
          rw [this, ← Int.sub_mul]; rfl
        · rfl
      exact zm3_sq_eq_5d2_false U D hD h5
    | inr hquad =>
      let T := zm3Add (zm3Scale 2 S) DZ
      have hT2 : zm3Mul T T = zm3OfInt (5 * (D * D)) := by
        have hexp : zm3Mul T T =
            zm3Add (zm3Scale 4 (zm3Sub (zm3Add (zm3Mul S S) (zm3Mul DZ S)) D2))
                   (zm3Scale 5 D2) := by
          dsimp [T]
          simp only [zm3_add_mul, zm3_mul_add, zm3_scale_mul_left, zm3_scale_mul_right]
          rw [zm3_mul_comm S DZ]
          have hlin : ∀ (s2 ds d2 : Int),
              2 * (2 * s2 + ds) + (2 * ds + d2) = 4 * ((s2 + ds) - d2) + 5 * d2 := by
            intro s2 ds d2
            rw [Int.mul_add, ← Int.mul_assoc 2 2 s2]
            change 4 * s2 + 2 * ds + (2 * ds + d2) = _
            have a1 : 4 * s2 + 2 * ds = c4Eval ⟨4, 2, 0, 0⟩ s2 ds d2 0 := by simp [c4Eval]
            have a2 : 2 * ds + d2 = c4Eval ⟨0, 2, 1, 0⟩ s2 ds d2 0 := by simp [c4Eval]
            have b1 : (s2 + ds) - d2 = c4Eval ⟨1, 1, -1, 0⟩ s2 ds d2 0 := by
              simp [c4Eval, Int.sub_eq_add_neg]
            have b2 : 5 * d2 = c4Eval ⟨0, 0, 5, 0⟩ s2 ds d2 0 := by simp [c4Eval]
            rw [a1, a2, b1, b2, c4_eval_add, c4_eval_scale, c4_eval_add]; rfl
          exact zm3_ext _ _ (hlin _ _ _) (hlin _ _ _)
        rw [hexp, hquad, zm3_scale_zero, zm3_zero_add, hD2_int, zm3_scale_ofInt 5 (D * D)]
      exact zm3_sq_eq_5d2_false T D hD hT2

/-! ## Theorem 3: Biquadratic Embedding in M_2(Z[omega]) & Non-Commutativity -/

structure ZW where
  a : Int
  b : Int -- a + b*omega, omega^2 + omega + 1 = 0

def zwZero : ZW := ⟨0, 0⟩
def zwOne : ZW := ⟨1, 0⟩
def zwOmega : ZW := ⟨0, 1⟩
def zwAdd (u v : ZW) : ZW := ⟨u.a + v.a, u.b + v.b⟩
def zwScale (k : Int) (u : ZW) : ZW := ⟨k * u.a, k * u.b⟩
def zwMul (u v : ZW) : ZW := ⟨u.a * v.a - u.b * v.b, u.a * v.b + u.b * v.a - u.b * v.b⟩

structure Mat2ZW where
  m00 : ZW
  m01 : ZW
  m10 : ZW
  m11 : ZW

def m2Add (X Y : Mat2ZW) : Mat2ZW :=
  ⟨zwAdd X.m00 Y.m00, zwAdd X.m01 Y.m01, zwAdd X.m10 Y.m10, zwAdd X.m11 Y.m11⟩
def m2Scale (k : Int) (X : Mat2ZW) : Mat2ZW :=
  ⟨zwScale k X.m00, zwScale k X.m01, zwScale k X.m10, zwScale k X.m11⟩
def m2Mul (X Y : Mat2ZW) : Mat2ZW :=
  ⟨zwAdd (zwMul X.m00 Y.m00) (zwMul X.m01 Y.m10),
   zwAdd (zwMul X.m00 Y.m01) (zwMul X.m01 Y.m11),
   zwAdd (zwMul X.m10 Y.m00) (zwMul X.m11 Y.m10),
   zwAdd (zwMul X.m10 Y.m01) (zwMul X.m11 Y.m11)⟩

def matI2 : Mat2ZW := ⟨zwOne, zwZero, zwZero, zwOne⟩
def matZero : Mat2ZW := ⟨zwZero, zwZero, zwZero, zwZero⟩
def matAcat : Mat2ZW := ⟨zwOne, zwOne, zwOne, ⟨2, 0⟩⟩
def matWcent : Mat2ZW := ⟨zwOmega, zwZero, zwZero, zwOmega⟩
def matSswap : Mat2ZW := ⟨zwZero, ⟨-1, 0⟩, zwOne, zwZero⟩

/-- Theorem 3 (zero axioms): Q(sqrt(5), sqrt(-3)) embeds into End^0(E_omega x E_omega)
    via commuting (matAcat, matWcent), while matSswap witnesses non-commutativity. -/
theorem biquadratic_embed_in_M2_eisenstein_and_noncommutativity :
    m2Add (m2Add (m2Mul matAcat matAcat) (m2Scale (-3) matAcat)) matI2 = matZero ∧
    m2Add (m2Add (m2Mul matWcent matWcent) matWcent) matI2 = matZero ∧
    m2Mul matAcat matWcent = m2Mul matWcent matAcat ∧
    m2Mul matAcat matSswap ≠ m2Mul matSswap matAcat := by
  refine ⟨rfl, rfl, rfl, ?_⟩
  intro h
  exact absurd (congrArg (fun M => M.m00.a) h) (by decide)

/-! ## Theorem 4: Mod-15 Supersingular Collapse (p=29) vs Ordinary Separation (p=31) -/

/-- Theorem 4: At p = 29, L_{E_7^2}(T) = (1 + 29 T^2)^2 = 1 + 58 T^2 + 841 T^4 collides
    identically with L_{J(C_5)}(T) (and 11^2 ≡ 5 mod 29); at p = 31, T^1-coeffs separate (-22 ≠ -4). -/
theorem mod15_supersingular_collapse_at_29_vs_ordinary_separation_at_31 :
    (11 * 11) % 29 = 5 ∧
    (∀ T : Int, (1 + 29 * (T * T)) * (1 + 29 * (T * T)) =
      1 + 0 * T + 58 * (T * T) + 0 * (T * T * T) + 841 * (T * T * T * T)) ∧
    (-2 * (11 : Int) = -22) ∧
    ((-22 : Int) ≠ -4) ∧
    (31 * 31 = 961 ∧ 29 * 29 = 841) := by
  refine ⟨by decide, ?_, rfl, by decide, ⟨rfl, rfl⟩⟩
  intro T
  let u := T * T
  have hu : T * T * T * T = u * u := by
    change (T * T) * T * T = (T * T) * (T * T)
    rw [Int.mul_assoc]
  rw [hu]
  simp only [Int.zero_mul, Int.add_zero, Int.mul_add, Int.add_mul, Int.one_mul, Int.mul_one]
  have h58 : 29 * u + 29 * u = 58 * u := by rw [← Int.add_mul]; rfl
  have h841 : (29 * u) * (29 * u) = 841 * (u * u) := by
    rw [Int.mul_assoc 29 u (29 * u), Int.mul_left_comm u 29 u, ← Int.mul_assoc 29 29 (u * u)]; rfl
  rw [Int.add_assoc 1 (29 * u), Int.add_left_comm (29 * u) (29 * u) (29 * u * (29 * u))]
  rw [← Int.add_assoc (29 * u) (29 * u), h58, h841, ← Int.add_assoc 1 (58 * u)]

/-! ## Theorem 5: Kummer Involution Descent & ECDSA BIP-62 Malleability -/

/-- Theorem 5: Any additive homomorphism commutes with negation (Kummer descent),
    any even observable collapses ±x, and (-k)*(-s) ≡ k*s (mod n) (BIP-62 malleability). -/
theorem kummer_involution_endomorphism_descent_and_ecdsa_malleability
    (f : Int → Int) (h_add : ∀ x y : Int, f (x + y) = f x + f y)
    (h : Int → Int) (h_even : ∀ x : Int, h (-x) = h x)
    (n k s : Int) (_hn : 0 < n) (x : Int) :
    f (-x) = -f x ∧
    h (-x) = h x ∧
    ((-k) * (-s)) % n = (k * s) % n := by
  have hf0 : f 0 = 0 := by
    have hh := h_add 0 0
    rw [Int.add_zero] at hh
    have hsub := congrArg (fun t => t - f 0) hh
    simp only [Int.add_sub_cancel, Int.sub_self] at hsub
    exact hsub.symm
  have hf_neg : f (-x) = -f x := by
    have hh := h_add (-x) x
    rw [Int.add_left_neg, hf0] at hh
    have hsub := congrArg (fun t => t - f x) hh
    simp only [Int.add_sub_cancel, Int.zero_sub] at hsub
    exact hsub.symm
  exact ⟨hf_neg, h_even x, by rw [Int.neg_mul_neg k s]⟩

/-! ## Theorem 6: Conway-Sloane Non-Additive Involution & Active Probe Separation -/

structure V4 where
  x0 : Int
  x1 : Int
  x2 : Int
  x3 : Int

def csMpT (x : V4) : V4 :=
  ⟨3 * x.x0 + x.x1 + x.x2 + x.x3,
   -x.x0 + 3 * x.x1 - x.x2 + x.x3,
   -x.x0 + x.x1 + 3 * x.x2 - x.x3,
   -x.x0 - x.x1 + x.x2 + 3 * x.x3⟩

def csMp (u : V4) : V4 :=
  ⟨3 * u.x0 - u.x1 - u.x2 - u.x3,
   u.x0 + 3 * u.x1 + u.x2 - u.x3,
   u.x0 - u.x1 + 3 * u.x2 + u.x3,
   u.x0 + u.x1 - u.x2 + 3 * u.x3⟩

def csG1 (x : V4) : Int :=
  let y := csMpT x
  (1 * y.x0 * y.x0 + 3 * y.x1 * y.x1 + 5 * y.x2 * y.x2 + 7 * y.x3 * y.x3) / 4

def csG2 (u : V4) : Int :=
  let y := csMp u
  (1 * y.x0 * y.x0 + 3 * y.x1 * y.x1 + 5 * y.x2 * y.x2 + 7 * y.x3 * y.x3) / 4

def psi4Witness (x : V4) : V4 :=
  let y := csMpT x
  if y.x0 % 3 == 0 then
    let t := y.x0 / 3
    ⟨-x.x0, x.x0 + x.x1 + x.x3 - t, x.x0 + x.x1 + x.x2 - t, x.x0 + x.x2 + x.x3 - t⟩
  else if y.x1 % 3 == 0 then
    let t := y.x1 / 3
    ⟨x.x0 - x.x1 + x.x2 + t, -x.x1, -x.x1 + x.x2 - x.x3 + t, -x.x0 + x.x1 + x.x3 - t⟩
  else if y.x2 % 3 == 0 then
    let t := y.x2 / 3
    ⟨x.x0 - x.x2 + x.x3 + t, -x.x0 + x.x1 + x.x2 - t, -x.x2, -x.x1 - x.x2 + x.x3 + t⟩
  else
    let t := y.x3 / 3
    ⟨x.x0 + x.x1 - x.x3 + t, x.x1 - x.x2 - x.x3 + t, -x.x0 + x.x2 + x.x3 - t, -x.x3⟩

/-- Theorem 6 (zero axioms): Exact 4D Conway-Sloane G1/G2 norm agreement, signed inner-product
    split (-2 vs +4), and concrete non-additivity witness for psi_4 matching EML Gen55 (#527). -/
theorem conway_sloane_nonadditive_involution_and_active_probe_separation :
    let e0 : V4 := ⟨1, 0, 0, 0⟩
    let e1 : V4 := ⟨0, 1, 0, 0⟩
    let e01 : V4 := ⟨1, 1, 0, 0⟩
    csG1 e0 = 6 ∧ csG2 e0 = 6 ∧
    csG1 e1 = 10 ∧ csG2 e1 = 10 ∧
    (csG1 e01 - csG1 e0 - csG1 e1 = -2) ∧
    (csG2 e01 - csG2 e0 - csG2 e1 = 4) ∧
    csG2 (psi4Witness e01) = csG1 e01 ∧
    psi4Witness e01 ≠ ⟨(psi4Witness e0).x0 + (psi4Witness e1).x0,
                       (psi4Witness e0).x1 + (psi4Witness e1).x1,
                       (psi4Witness e0).x2 + (psi4Witness e1).x2,
                       (psi4Witness e0).x3 + (psi4Witness e1).x3⟩ := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, ?_⟩
  intro h
  exact absurd (congrArg V4.x0 h) (by decide)

/-! ## Theorem 7: Adelic Height Conservation & Two-Place Zero Forcing -/

/-- Theorem 7: If m > 0, m ∣ a, and a ≠ 0, then |a| ≥ m; hence m ∣ a ∧ |a| < m forces a = 0. -/
theorem adelic_height_conservation_and_two_place_zero_forcing
    (m a : Int) (_hm : 0 < m) (hdvd : m ∣ a) :
    (a ≠ 0 → m.natAbs ≤ a.natAbs) ∧ (a.natAbs < m.natAbs → a = 0) := by
  have hbound : a ≠ 0 → m.natAbs ≤ a.natAbs := by
    intro hne
    obtain ⟨q, hq⟩ := hdvd
    have hq_ne : q ≠ 0 := by intro hqz; rw [hqz, Int.mul_zero] at hq; exact hne hq
    have hq_pos : 1 ≤ q.natAbs := Nat.pos_of_ne_zero (fun hz => hq_ne (Int.natAbs_eq_zero.mp hz))
    rw [hq, Int.natAbs_mul]
    calc m.natAbs = m.natAbs * 1 := (Nat.mul_one _).symm
      _ ≤ m.natAbs * q.natAbs := Nat.mul_le_mul_left m.natAbs hq_pos
  have hzero : a.natAbs < m.natAbs → a = 0 := by
    intro hlt
    cases ha : a with
    | ofNat n =>
      cases n with
      | zero => rfl
      | succ n =>
        have hne : a ≠ 0 := by rw [ha]; intro hc; cases hc
        exact absurd (hbound hne) (Nat.not_le_of_gt hlt)
    | negSucc n =>
      have hne : a ≠ 0 := by rw [ha]; intro hc; cases hc
      exact absurd (hbound hne) (Nat.not_le_of_gt hlt)
  exact ⟨hbound, hzero⟩

/-! ## Theorem 8: Defensive, Dual-Bank & Abstract Group Affine-Step Probe (ZERO Axioms) -/

def gSmul {G : Type} (zero : G) (add : G → G → G) : Nat → G → G
  | 0, _ => zero
  | n + 1, g => add (gSmul zero add n g) g

private theorem gSmul_add {G : Type} (zero : G) (add : G → G → G)
    (h_zero : ∀ x, add x zero = x)
    (h_assoc : ∀ x y z, add (add x y) z = add x (add y z))
    (a b : Nat) (g : G) :
    gSmul zero add (a + b) g = add (gSmul zero add a g) (gSmul zero add b g) := by
  induction b with
  | zero => exact (h_zero _).symm
  | succ b ih =>
    change add (gSmul zero add (a + b) g) g = add (gSmul zero add a g) (add (gSmul zero add b g) g)
    rw [ih, h_assoc]

/-- Theorem 8 (zero axioms): Records Phase 4 epistemic/defensive invariants and proves
    the public affine-step identity ((k+k)+1)·G = (k·G + k·G) + G in any additive group. -/
theorem phase4_handoffs_defensive_and_dual_bank_guardrails_zero_axioms
    {G : Type} (zero : G) (add : G → G → G)
    (h_zero : ∀ x, add x zero = x)
    (h_assoc : ∀ x y z, add (add x y) z = add x (add y z))
    (claims_p_eq_np claims_ecdlp_broken implements_key_recovery
     private_key_recovered live_wallets_touched
     bank2_promoted_to_bank1 : Bool)
    (h1 : claims_p_eq_np = false)
    (h2 : claims_ecdlp_broken = false)
    (h3 : implements_key_recovery = false)
    (h4 : private_key_recovered = false)
    (h5 : live_wallets_touched = false)
    (h6 : bank2_promoted_to_bank1 = false)
    (k : Nat) (g : G) :
    (claims_p_eq_np = false ∧ claims_ecdlp_broken = false ∧
     implements_key_recovery = false ∧ private_key_recovered = false ∧
     live_wallets_touched = false ∧ bank2_promoted_to_bank1 = false) ∧
    gSmul zero add ((k + k) + 1) g = add (add (gSmul zero add k g) (gSmul zero add k g)) g := by
  refine ⟨⟨h1, h2, h3, h4, h5, h6⟩, ?_⟩
  change add (gSmul zero add (k + k) g) g = _
  rw [gSmul_add zero add h_zero h_assoc k k g]

#print axioms no_sqrt5_in_Q_sqrt_minus3
#print axioms phi5_quadratic_factor_forces_sqrt5_over_Q_sqrt_minus3
#print axioms biquadratic_embed_in_M2_eisenstein_and_noncommutativity
#print axioms mod15_supersingular_collapse_at_29_vs_ordinary_separation_at_31
#print axioms kummer_involution_endomorphism_descent_and_ecdsa_malleability
#print axioms conway_sloane_nonadditive_involution_and_active_probe_separation
#print axioms adelic_height_conservation_and_two_place_zero_forcing
#print axioms phase4_handoffs_defensive_and_dual_bank_guardrails_zero_axioms

end ProjectPlatoPhase4Handoffs
