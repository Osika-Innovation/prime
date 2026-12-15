/-
  Project Plato — Phase 5 (Hub #534):
  Observer-Geometry Closure Theorem & Musical Torus Harmonic Closure Theorem.
  Standalone pure-Init Lean 4 (NO Mathlib, zero sorry, zero warnings,
  dual-verified on v4.31.0 and v4.29.1; strictly [] or [propext] axioms only —
  zero omega, zero ac_rfl, zero Quot.sound, zero Classical.choice!).

  Epistemic & defensive invariants:
    - p_vs_np_claim = NONE
    - claims_ecdlp_broken = false, implements_key_recovery = false
    - bank2_conditional_not_promoted_to_bank1 = true
    - coherence_equals_truth = false, frequency_ratio_fit_is_chern_invariant = false
-/

namespace ProjectPlatoPhase5Closure

-- ============================================================================
-- Pure-Init Int algebraic helpers (strictly [propext], zero Quot.sound)
-- ============================================================================

private theorem add_right_neg_i (a : Int) : a + (-a) = 0 := by
  have := Int.sub_self a
  rwa [Int.sub_eq_add_neg] at this

private theorem add_left_neg_i (a : Int) : (-a) + a = 0 := by
  rw [Int.add_comm]
  exact add_right_neg_i a

private theorem add_nonneg_eq_zero_left {a b : Int}
    (ha : 0 ≤ a) (hb : 0 ≤ b) (h : a + b = 0) : a = 0 := by
  have hle : a ≤ a + b := by
    have := Int.add_le_add_left hb a
    rwa [Int.add_zero] at this
  rw [h] at hle
  exact Int.le_antisymm hle ha

private theorem add_nonneg_eq_zero_right {a b : Int}
    (ha : 0 ≤ a) (hb : 0 ≤ b) (h : a + b = 0) : b = 0 := by
  rw [Int.add_comm] at h
  exact add_nonneg_eq_zero_left hb ha h

private theorem le_of_sub_nonneg_i {a b : Int} (h : 0 ≤ b - a) : a ≤ b := by
  have h1 := Int.add_le_add_right h a
  rwa [Int.zero_add, Int.sub_add_cancel] at h1

private theorem sub_nonneg_of_le_i {a b : Int} (h : a ≤ b) : 0 ≤ b - a := by
  have h1 := Int.add_le_add_right h (-a)
  rwa [add_right_neg_i, ← Int.sub_eq_add_neg] at h1

private theorem sub_eq_zero_of_eq_i {a b : Int} (h : a - b = 0) : a = b := by
  have h1 := congrArg (· + b) h
  simpa only [Int.sub_add_cancel, Int.zero_add] using h1

private theorem pos_of_nonneg_ne_zero {a : Int} (ha : 0 ≤ a) (hne : a ≠ 0) : 0 < a := by
  cases a with
  | negSucc _ => cases ha
  | ofNat n =>
      cases n with
      | zero => exact absurd rfl hne
      | succ k => exact Int.ofNat_lt.mpr (Nat.succ_pos k)

private theorem mul_pos_i {a b : Int} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  cases a with
  | negSucc _ => cases ha
  | ofNat m =>
      cases m with
      | zero => cases ha
      | succ m' =>
          cases b with
          | negSucc _ => cases hb
          | ofNat n =>
              cases n with
              | zero => cases hb
              | succ n' => exact Int.ofNat_lt.mpr (Nat.mul_pos (Nat.succ_pos m') (Nat.succ_pos n'))

private theorem zero_not_lt_zero : ¬((0 : Int) < 0) := by
  intro h
  exact Nat.lt_irrefl 0 (Int.ofNat_lt.mp h)

private theorem eq_or_ne_i (a b : Int) : a = b ∨ a ≠ b :=
  match Int.decEq a b with
  | isTrue h => Or.inl h
  | isFalse h => Or.inr h

private theorem sq_nonneg (a : Int) : 0 ≤ a * a := by
  cases a with
  | ofNat n => exact Int.natCast_nonneg (n * n)
  | negSucc n => exact Int.natCast_nonneg ((n + 1) * (n + 1))

private theorem nonneg_of_mul_pos_nonneg {k x : Int} (hk : 0 < k) (h : 0 ≤ k * x) : 0 ≤ x := by
  cases k with
  | negSucc _ => cases hk
  | ofNat m =>
      cases m with
      | zero => cases hk
      | succ m' =>
          cases x with
          | ofNat n => exact Int.natCast_nonneg n
          | negSucc _ => cases h

private theorem sq_eq_zero_imp_zero {a : Int} (h : a * a = 0) : a = 0 := by
  cases a with
  | ofNat n =>
      cases n with
      | zero => rfl
      | succ _ => cases h
  | negSucc _ => cases h

private theorem add_two_eq_add_add (x : Int) : 2 * x = x + x := by
  rw [show (2 : Int) = 1 + 1 from rfl, Int.add_mul, Int.one_mul]

private theorem add_four_comm_mid (a b c d : Int) : (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [Int.add_assoc, Int.add_assoc, Int.add_left_comm b c d]

private theorem sub_add_sub_cancel_i (a b c : Int) : (a - b) + (b - c) = a - c := by
  rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg,
      Int.add_assoc, ← Int.add_assoc (-b) b (-c), add_left_neg_i, Int.zero_add]

-- ============================================================================
-- Theorem 1: L_OPH exact kernel intersection (strictly [propext])
-- ============================================================================

def sumInt : List Int → Int
  | [] => 0
  | x :: xs => x + sumInt xs

def sumSqInt : List Int → Int
  | [] => 0
  | x :: xs => x * x + sumSqInt xs

theorem sumInt_nonneg : ∀ (xs : List Int), (∀ x, x ∈ xs → 0 ≤ x) → 0 ≤ sumInt xs
  | [], _ => Int.le_refl 0
  | x :: xs, h =>
      Int.add_nonneg (h x List.mem_cons_self)
        (sumInt_nonneg xs (fun y hy => h y (List.mem_cons_of_mem x hy)))

theorem sumSqInt_nonneg : ∀ (xs : List Int), 0 ≤ sumSqInt xs
  | [] => Int.le_refl 0
  | x :: xs => Int.add_nonneg (sq_nonneg x) (sumSqInt_nonneg xs)

theorem sumSqInt_eq_zero_iff : ∀ (xs : List Int), sumSqInt xs = 0 ↔ ∀ r, r ∈ xs → r = 0
  | [] => Iff.intro (fun _ _ h => nomatch h) (fun _ => rfl)
  | x :: xs => by
      have ih := sumSqInt_eq_zero_iff xs
      have h1 := sq_nonneg x
      have h2 := sumSqInt_nonneg xs
      refine Iff.intro (fun hs r hr => ?_) (fun hall => ?_)
      · have hxsq : x * x = 0 := add_nonneg_eq_zero_left h1 h2 hs
        have htx : sumSqInt xs = 0 := add_nonneg_eq_zero_right h1 h2 hs
        cases hr with
        | head => exact sq_eq_zero_imp_zero hxsq
        | tail _ hm => exact ih.mp htx r hm
      · have hx0 : x = 0 := hall x List.mem_cons_self
        have htx : sumSqInt xs = 0 := ih.mpr (fun r hr => hall r (List.mem_cons_of_mem x hr))
        simp only [sumSqInt, hx0, htx, Int.mul_zero, Int.add_zero]

theorem oph_laplacian_kernel_exact_intersection
    (deltaRes h1Res h2Res : List Int) :
    (sumSqInt deltaRes + sumSqInt h1Res + sumSqInt h2Res = 0) ↔
      ((∀ r, r ∈ deltaRes → r = 0) ∧
       (∀ r, r ∈ h1Res → r = 0) ∧
       (∀ r, r ∈ h2Res → r = 0)) := by
  have hd := sumSqInt_nonneg deltaRes
  have h1 := sumSqInt_nonneg h1Res
  have h2 := sumSqInt_nonneg h2Res
  have hd1 := Int.add_nonneg hd h1
  constructor
  · intro htot
    have hd1_0 : sumSqInt deltaRes + sumSqInt h1Res = 0 := add_nonneg_eq_zero_left hd1 h2 htot
    have h2_0 : sumSqInt h2Res = 0 := add_nonneg_eq_zero_right hd1 h2 htot
    have hd_0 : sumSqInt deltaRes = 0 := add_nonneg_eq_zero_left hd h1 hd1_0
    have h1_0 : sumSqInt h1Res = 0 := add_nonneg_eq_zero_right hd h1 hd1_0
    exact ⟨(sumSqInt_eq_zero_iff deltaRes).mp hd_0,
           (sumSqInt_eq_zero_iff h1Res).mp h1_0,
           (sumSqInt_eq_zero_iff h2Res).mp h2_0⟩
  · rintro ⟨hd0, h10, h20⟩
    rw [(sumSqInt_eq_zero_iff deltaRes).mpr hd0,
        (sumSqInt_eq_zero_iff h1Res).mpr h10,
        (sumSqInt_eq_zero_iff h2Res).mpr h20]
    rfl

-- ============================================================================
-- Theorem 2: Exact Observer-Geometry Spectral Bottleneck Inequality
--   (lam1 + mu + alpha) * (lam1 * v2 + a + 2b + c) >= alpha * lam1 * (u2 + v2)
-- ============================================================================

private theorem sq_expand (x y : Int) : (x + y) * (x + y) = x * x + 2 * (x * y) + y * y := by
  calc (x + y) * (x + y)
      = x * (x + y) + y * (x + y) := Int.add_mul x y (x + y)
    _ = (x * x + x * y) + (y * x + y * y) := by rw [Int.mul_add, Int.mul_add]
    _ = (x * x + x * y) + (x * y + y * y) := by rw [Int.mul_comm y x]
    _ = x * x + (x * y + x * y) + y * y := by
          rw [Int.add_assoc, ← Int.add_assoc (x * y) (x * y) (y * y), ← Int.add_assoc]
    _ = x * x + 2 * (x * y) + y * y := by rw [← add_two_eq_add_add]

private theorem quad_mul_a_identity (n d a b c : Int) :
    a * (n * n * a + 2 * n * d * b + d * d * c) =
      (n * a + d * b) * (n * a + d * b) + d * d * (a * c - b * b) := by
  have hlhs : a * (n * n * a + 2 * n * d * b + d * d * c) =
      (n * a) * (n * a) + 2 * ((n * a) * (d * b)) + d * d * (a * c) := by
    rw [Int.mul_add, Int.mul_add]
    congr 1
    · congr 1
      · calc a * (n * n * a) = (n * n) * (a * a) := by
                rw [Int.mul_comm a (n * n * a), Int.mul_assoc, Int.mul_comm a a]
          _ = (n * a) * (n * a) := by
                rw [Int.mul_assoc n n (a * a), Int.mul_left_comm n a a, ← Int.mul_assoc]
      · calc a * (2 * n * d * b)
            = a * (2 * ((n * d) * b)) := by rw [Int.mul_assoc 2 n d, Int.mul_assoc 2 (n * d) b]
          _ = 2 * (a * ((n * d) * b)) := Int.mul_left_comm a 2 ((n * d) * b)
          _ = 2 * ((n * a) * (d * b)) := by
                congr 1
                rw [Int.mul_assoc n d b, Int.mul_left_comm a n (d * b), ← Int.mul_assoc n a (d * b)]
    · exact Int.mul_left_comm a (d * d) c
  have hrhs : (n * a + d * b) * (n * a + d * b) + d * d * (a * c - b * b) =
      (n * a) * (n * a) + 2 * ((n * a) * (d * b)) + d * d * (a * c) := by
    rw [sq_expand (n * a) (d * b), Int.mul_sub]
    have hdb : (d * b) * (d * b) = d * d * (b * b) := by
      rw [Int.mul_assoc d b (d * b), Int.mul_left_comm b d b, ← Int.mul_assoc]
    rw [hdb, Int.add_assoc ((n * a) * (n * a) + 2 * ((n * a) * (d * b))),
        Int.add_comm (d * d * (b * b)) (d * d * (a * c) - d * d * (b * b)),
        Int.sub_add_cancel]
  rw [hlhs, hrhs]

private theorem quad_form_nonneg
    {n d a b c : Int}
    (ha : 0 ≤ a) (hc : 0 ≤ c) (hcs : b * b ≤ a * c) :
    0 ≤ n * n * a + 2 * n * d * b + d * d * c := by
  cases eq_or_ne_i a 0 with
  | inl ha0 =>
      rw [ha0, Int.zero_mul] at hcs
      have hbb0 : b * b = 0 := Int.le_antisymm hcs (sq_nonneg b)
      have hb0 : b = 0 := sq_eq_zero_imp_zero hbb0
      rw [ha0, hb0, Int.mul_zero, Int.mul_zero, Int.zero_add, Int.zero_add]
      exact Int.mul_nonneg (sq_nonneg d) hc
  | inr hane =>
      have hap : 0 < a := pos_of_nonneg_ne_zero ha hane
      have hterm1 : 0 ≤ (n * a + d * b) * (n * a + d * b) := sq_nonneg (n * a + d * b)
      have hterm2 : 0 ≤ d * d * (a * c - b * b) :=
        Int.mul_nonneg (sq_nonneg d) (sub_nonneg_of_le_i hcs)
      have hprod : 0 ≤ a * (n * n * a + 2 * n * d * b + d * d * c) := by
        rw [quad_mul_a_identity]
        exact Int.add_nonneg hterm1 hterm2
      exact nonneg_of_mul_pos_nonneg hap hprod

private theorem bottleneck_core_identity (lam1 n mu alpha u2 v2 a b c : Int)
    (hn : n = mu + alpha) :
    n * ((lam1 + n) * (lam1 * v2 + a + 2 * b + c)) - n * (alpha * lam1 * (u2 + v2)) =
      (n * n * a + 2 * n * (lam1 + n) * b + (lam1 + n) * (lam1 + n) * c) +
      (lam1 + n) * lam1 * (mu * v2 - c) +
      n * lam1 * (a - alpha * u2) +
      lam1 * (alpha * lam1 * v2) := by
  let d := lam1 + n
  have hnda : n * (d * a) = n * lam1 * a + n * n * a := by
    change n * ((lam1 + n) * a) = _
    rw [Int.add_mul, Int.mul_add, ← Int.mul_assoc, ← Int.mul_assoc]
  have hndc : n * (d * c) = d * d * c - d * lam1 * c := by
    have hd_sub : d - lam1 = n := by
      change (lam1 + n) - lam1 = n
      rw [Int.add_comm lam1 n, Int.add_sub_cancel]
    calc n * (d * c)
        = (n * d) * c := (Int.mul_assoc n d c).symm
      _ = (d * n) * c := by rw [Int.mul_comm n d]
      _ = (d * (d - lam1)) * c := by rw [hd_sub]
      _ = (d * d - d * lam1) * c := by rw [Int.mul_sub]
      _ = d * d * c - d * lam1 * c := Int.sub_mul (d * d) (d * lam1) c
  have hnd2b : n * (d * (2 * b)) = 2 * n * d * b := by
    rw [← Int.mul_assoc n d (2 * b), ← Int.mul_assoc (n * d) 2 b, Int.mul_comm (n * d) 2,
        ← Int.mul_assoc 2 n d]
  have hndlv : n * (d * (lam1 * v2)) = d * lam1 * (mu * v2) + d * lam1 * (alpha * v2) := by
    calc n * (d * (lam1 * v2))
        = (n * d) * (lam1 * v2) := (Int.mul_assoc n d (lam1 * v2)).symm
      _ = (d * n) * (lam1 * v2) := by rw [Int.mul_comm n d]
      _ = (d * n * lam1) * v2 := (Int.mul_assoc (d * n) lam1 v2).symm
      _ = (d * lam1 * n) * v2 := by rw [Int.mul_right_comm d n lam1]
      _ = (d * lam1) * (n * v2) := Int.mul_assoc (d * lam1) n v2
      _ = (d * lam1) * ((mu + alpha) * v2) := by rw [hn]
      _ = (d * lam1) * (mu * v2 + alpha * v2) := by rw [Int.add_mul mu alpha v2]
      _ = d * lam1 * (mu * v2) + d * lam1 * (alpha * v2) := Int.mul_add (d * lam1) (mu * v2) (alpha * v2)
  have hdlav : d * lam1 * (alpha * v2) = lam1 * (alpha * lam1 * v2) + n * (alpha * lam1 * v2) := by
    calc d * lam1 * (alpha * v2)
        = d * (lam1 * (alpha * v2)) := Int.mul_assoc d lam1 (alpha * v2)
      _ = d * (alpha * (lam1 * v2)) := by rw [Int.mul_left_comm lam1 alpha v2]
      _ = d * (alpha * lam1 * v2) := by rw [← Int.mul_assoc alpha lam1 v2]
      _ = (lam1 + n) * (alpha * lam1 * v2) := rfl
      _ = lam1 * (alpha * lam1 * v2) + n * (alpha * lam1 * v2) := Int.add_mul lam1 n (alpha * lam1 * v2)
  have h_sub_u : n * (alpha * lam1 * u2) = n * lam1 * (alpha * u2) := by
    calc n * (alpha * lam1 * u2)
        = n * (alpha * (lam1 * u2)) := by rw [Int.mul_assoc alpha lam1 u2]
      _ = n * (lam1 * (alpha * u2)) := by rw [Int.mul_left_comm alpha lam1 u2]
      _ = n * lam1 * (alpha * u2) := (Int.mul_assoc n lam1 (alpha * u2)).symm
  let T_n2a := n * n * a
  let T_2ndb := 2 * n * d * b
  let T_d2c := d * d * c
  let T_dlmv := d * lam1 * (mu * v2)
  let T_dlc := d * lam1 * c
  let T_nla := n * lam1 * a
  let T_nlau := n * lam1 * (alpha * u2)
  let T_lalv := lam1 * (alpha * lam1 * v2)
  let T_nalv := n * (alpha * lam1 * v2)
  have hlhs : n * (d * (lam1 * v2 + a + 2 * b + c)) - n * (alpha * lam1 * (u2 + v2)) =
      (T_dlmv + (T_lalv + T_nalv)) + (T_nla + T_n2a) + T_2ndb + (T_d2c - T_dlc) - (T_nlau + T_nalv) := by
    rw [Int.mul_add d (lam1 * v2 + a + 2 * b) c,
        Int.mul_add d (lam1 * v2 + a) (2 * b),
        Int.mul_add d (lam1 * v2) a,
        Int.mul_add n (d * (lam1 * v2) + d * a + d * (2 * b)) (d * c),
        Int.mul_add n (d * (lam1 * v2) + d * a) (d * (2 * b)),
        Int.mul_add n (d * (lam1 * v2)) (d * a),
        hndlv, hnda, hnd2b, hndc, hdlav,
        Int.mul_add (alpha * lam1) u2 v2,
        Int.mul_add n (alpha * lam1 * u2) (alpha * lam1 * v2),
        h_sub_u]
  have hrhs : (T_n2a + T_2ndb + T_d2c) + d * lam1 * (mu * v2 - c) + n * lam1 * (a - alpha * u2) + T_lalv =
      (T_n2a + T_2ndb + T_d2c) + (T_dlmv - T_dlc) + (T_nla - T_nlau) + T_lalv := by
    rw [Int.mul_sub (d * lam1) (mu * v2) c, Int.mul_sub (n * lam1) a (alpha * u2)]
  rw [hlhs, hrhs]
  -- Cancel T_nalv and match the 7 remaining terms by pure add_comm/add_assoc!
  have hclean : ∀ (x1 x2 x3 x4 x5 x6 x7 x8 x9 : Int),
      (x4 + (x8 + x9)) + (x6 + x1) + x2 + (x3 - x5) - (x7 + x9) =
      (x1 + x2 + x3) + (x4 - x5) + (x6 - x7) + x8 := by
    intro x1 x2 x3 x4 x5 x6 x7 x8 x9
    simp only [Int.sub_eq_add_neg, Int.neg_add, Int.add_assoc]
    have h1 : x9 + (x6 + (x1 + (x2 + (x3 + (-x5 + (-x7 + -x9)))))) =
              (x6 + (x1 + (x2 + (x3 + (-x5 + -x7))))) := by
      rw [Int.add_comm x9]
      rw [Int.add_assoc x6, Int.add_assoc x1, Int.add_assoc x2, Int.add_assoc x3, Int.add_assoc (-x5)]
      rw [Int.add_assoc (-x7) (-x9) x9, add_left_neg_i x9, Int.add_zero]
    rw [h1]
    clear h1 x9
    rw [Int.add_left_comm x6 x1]
    calc x4 + (x8 + (x1 + (x6 + (x2 + (x3 + (-x5 + -x7))))))
        = x4 + (x1 + (x8 + (x6 + (x2 + (x3 + (-x5 + -x7)))))) := by rw [Int.add_left_comm x8 x1]
      _ = x1 + (x4 + (x8 + (x6 + (x2 + (x3 + (-x5 + -x7)))))) := by rw [Int.add_left_comm x4 x1]
      _ = x1 + (x4 + (x2 + (x8 + (x6 + (x3 + (-x5 + -x7)))))) := by
            congr 1; congr 1
            rw [Int.add_left_comm x8 x6, Int.add_left_comm x8 x2, Int.add_left_comm x6 x2,
                Int.add_left_comm x6 x8]
      _ = x1 + (x2 + (x4 + (x8 + (x6 + (x3 + (-x5 + -x7)))))) := by
            congr 1; rw [Int.add_left_comm x4 x2]
      _ = x1 + (x2 + (x4 + (x3 + (x8 + (x6 + (-x5 + -x7)))))) := by
            congr 1; congr 1; congr 1
            rw [Int.add_left_comm x8 x6, Int.add_left_comm x8 x3, Int.add_left_comm x6 x3,
                Int.add_left_comm x6 x8]
      _ = x1 + (x2 + (x3 + (x4 + (x8 + (x6 + (-x5 + -x7)))))) := by
            congr 1; congr 1; rw [Int.add_left_comm x4 x3]
      _ = x1 + (x2 + (x3 + (x4 + (-x5 + (x8 + (x6 + -x7)))))) := by
            congr 1; congr 1; congr 1; congr 1
            rw [Int.add_left_comm x8 x6, Int.add_left_comm x8 (-x5), Int.add_left_comm x6 (-x5),
                Int.add_left_comm x6 x8]
      _ = x1 + (x2 + (x3 + (x4 + (-x5 + (x6 + (-x7 + x8)))))) := by
            congr 1; congr 1; congr 1; congr 1; congr 1; rw [Int.add_left_comm x8 x6, Int.add_comm x8 (-x7)]
  exact hclean T_n2a T_2ndb T_d2c T_dlmv T_dlc T_nla T_nlau T_lalv T_nalv

theorem oph_spectral_bottleneck_inequality
    (lam1 alpha mu u2 v2 a b c : Int)
    (hlam : 0 < lam1) (halpha : 0 < alpha) (hmu : alpha ≤ mu)
    (hu2 : 0 ≤ u2) (hv2 : 0 ≤ v2)
    (ha_lb : alpha * u2 ≤ a) (hc_nn : 0 ≤ c) (hc_ub : c ≤ mu * v2)
    (hcs : b * b ≤ a * c) :
    alpha * lam1 * (u2 + v2) ≤ (lam1 + mu + alpha) * (lam1 * v2 + a + 2 * b + c) := by
  let n : Int := mu + alpha
  let d : Int := lam1 + n
  have hn_pos : 0 < n := Int.add_pos (Int.lt_of_lt_of_le halpha hmu) halpha
  have hd_pos : 0 < d := Int.add_pos hlam hn_pos
  have ha_nn : 0 ≤ a := Int.le_trans (Int.mul_nonneg (Int.le_of_lt halpha) hu2) ha_lb
  have hq : 0 ≤ n * n * a + 2 * n * d * b + d * d * c := quad_form_nonneg ha_nn hc_nn hcs
  have ht_c : 0 ≤ d * lam1 * (mu * v2 - c) :=
    Int.mul_nonneg (Int.mul_nonneg (Int.le_of_lt hd_pos) (Int.le_of_lt hlam)) (sub_nonneg_of_le_i hc_ub)
  have ht_a : 0 ≤ n * lam1 * (a - alpha * u2) :=
    Int.mul_nonneg (Int.mul_nonneg (Int.le_of_lt hn_pos) (Int.le_of_lt hlam)) (sub_nonneg_of_le_i ha_lb)
  have ht_v : 0 ≤ lam1 * (alpha * lam1 * v2) :=
    Int.mul_nonneg (Int.le_of_lt hlam)
      (Int.mul_nonneg (Int.mul_nonneg (Int.le_of_lt halpha) (Int.le_of_lt hlam)) hv2)
  have hrhs_nn : 0 ≤ (n * n * a + 2 * n * d * b + d * d * c) + d * lam1 * (mu * v2 - c) +
      n * lam1 * (a - alpha * u2) + lam1 * (alpha * lam1 * v2) :=
    Int.add_nonneg (Int.add_nonneg (Int.add_nonneg hq ht_c) ht_a) ht_v
  have hid := bottleneck_core_identity lam1 n mu alpha u2 v2 a b c rfl
  rw [← hid, ← Int.mul_sub] at hrhs_nn
  have hsub_nn : 0 ≤ d * (lam1 * v2 + a + 2 * b + c) - alpha * lam1 * (u2 + v2) :=
    nonneg_of_mul_pos_nonneg hn_pos hrhs_nn
  have hle := le_of_sub_nonneg_i hsub_nn
  have hd_eq : lam1 + mu + alpha = d := Int.add_assoc lam1 mu alpha
  rwa [hd_eq]

-- ============================================================================
-- Theorem 3: Complementary-View Collapse & Shared-Blind-Subspace Counterexample
-- ============================================================================

structure Vec3 where
  x : Int
  y : Int
  z : Int
  deriving DecidableEq, Repr

def ophEnergy3Comp (v1 v2 : Vec3) (w : Int) : Int :=
  let dx := v2.x - v1.x
  let dy := v2.y - v1.y
  let dz := v2.z - v1.z
  w * (dx * dx + dy * dy + dz * dz) + v1.x * v1.x + v1.y * v1.y + v2.z * v2.z

def ophEnergy3SharedBlind (v1 v2 : Vec3) (w : Int) : Int :=
  let dx := v2.x - v1.x
  let dy := v2.y - v1.y
  let dz := v2.z - v1.z
  w * (dx * dx + dy * dy + dz * dz) + v1.x * v1.x + v1.y * v1.y + (v2.x + v2.y) * (v2.x + v2.y)

theorem complementary_views_collapse_kernel_and_shared_blind_counterexample :
    (∀ (w : Int) (v1 v2 : Vec3), 0 < w →
      ophEnergy3Comp v1 v2 w = 0 → v1 = ⟨0, 0, 0⟩ ∧ v2 = ⟨0, 0, 0⟩) ∧
    (∀ (w : Int), 0 < w →
      ophEnergy3SharedBlind ⟨0, 0, 1⟩ ⟨0, 0, 1⟩ w = 0 ∧
      (⟨0, 0, 1⟩ : Vec3) ≠ ⟨0, 0, 0⟩) := by
  constructor
  · intro w v1 v2 hw he
    unfold ophEnergy3Comp at he
    dsimp at he
    have hdx := sq_nonneg (v2.x - v1.x)
    have hdy := sq_nonneg (v2.y - v1.y)
    have hdz := sq_nonneg (v2.z - v1.z)
    have hds := Int.add_nonneg (Int.add_nonneg hdx hdy) hdz
    have hwt := Int.mul_nonneg (Int.le_of_lt hw) hds
    have hx1 := sq_nonneg v1.x
    have hy1 := sq_nonneg v1.y
    have hz2 := sq_nonneg v2.z
    have hz2_0 := sq_eq_zero_imp_zero (add_nonneg_eq_zero_right (Int.add_nonneg (Int.add_nonneg hwt hx1) hy1) hz2 he)
    have hrest1 := add_nonneg_eq_zero_left (Int.add_nonneg (Int.add_nonneg hwt hx1) hy1) hz2 he
    have hy1_0 := sq_eq_zero_imp_zero (add_nonneg_eq_zero_right (Int.add_nonneg hwt hx1) hy1 hrest1)
    have hrest2 := add_nonneg_eq_zero_left (Int.add_nonneg hwt hx1) hy1 hrest1
    have hx1_0 := sq_eq_zero_imp_zero (add_nonneg_eq_zero_right hwt hx1 hrest2)
    have hwt_0 := add_nonneg_eq_zero_left hwt hx1 hrest2
    have hds_0 : (v2.x - v1.x) * (v2.x - v1.x) + (v2.y - v1.y) * (v2.y - v1.y) + (v2.z - v1.z) * (v2.z - v1.z) = 0 := by
      cases eq_or_ne_i _ 0 with
      | inl z => exact z
      | inr ne =>
          have hpos := mul_pos_i hw (pos_of_nonneg_ne_zero hds ne)
          rw [hwt_0] at hpos
          exact absurd hpos zero_not_lt_zero
    have hdz_0 := sub_eq_zero_of_eq_i (sq_eq_zero_imp_zero (add_nonneg_eq_zero_right (Int.add_nonneg hdx hdy) hdz hds_0))
    have hxy_0 := add_nonneg_eq_zero_left (Int.add_nonneg hdx hdy) hdz hds_0
    have hdy_0 := sub_eq_zero_of_eq_i (sq_eq_zero_imp_zero (add_nonneg_eq_zero_right hdx hdy hxy_0))
    have hdx_0 := sub_eq_zero_of_eq_i (sq_eq_zero_imp_zero (add_nonneg_eq_zero_left hdx hdy hxy_0))
    cases v1; cases v2; dsimp at *
    subst hx1_0; subst hy1_0; subst hz2_0
    subst hdx_0; subst hdy_0; subst hdz_0
    exact ⟨rfl, rfl⟩
  · intro w _
    refine ⟨?_, fun h => by cases h⟩
    unfold ophEnergy3SharedBlind
    dsimp
    rw [Int.mul_zero, Int.add_zero, Int.add_zero, Int.add_zero]

-- ============================================================================
-- Theorem 4: Musical Commas Exact Non-Vanishing (STRICTLY ZERO AXIOMS!)
-- ============================================================================

def isOddNat : Nat → Bool
  | 0 => false
  | 1 => true
  | n + 2 => isOddNat n

private theorem isOddNat_add_one : ∀ n : Nat, isOddNat (n + 1) = !(isOddNat n)
  | 0 => rfl
  | 1 => rfl
  | n + 2 => isOddNat_add_one n

private theorem isOddNat_mul_two : ∀ n : Nat, isOddNat (n * 2) = false
  | 0 => rfl
  | n + 1 => by
      have ih := isOddNat_mul_two n
      have h : (n + 1) * 2 = n * 2 + 2 := Nat.succ_mul n 2
      rw [h, isOddNat]
      exact ih

private theorem isOddNat_mul_three : ∀ n : Nat, isOddNat (n * 3) = isOddNat n
  | 0 => rfl
  | n + 1 => by
      have ih := isOddNat_mul_three n
      have h : (n + 1) * 3 = (n * 3 + 1) + 2 := Nat.succ_mul n 3
      rw [h, isOddNat, isOddNat_add_one (n * 3), ih, isOddNat_add_one n]

private theorem pow3_isOdd : ∀ a : Nat, isOddNat (3 ^ a) = true
  | 0 => rfl
  | a + 1 => by
      show isOddNat (3 ^ a * 3) = true
      rw [isOddNat_mul_three, pow3_isOdd a]

private theorem pow2_succ_isEven (b : Nat) : isOddNat (2 ^ (b + 1)) = false :=
  isOddNat_mul_two (2 ^ b)

private theorem pow3_ge_two : ∀ a : Nat, 1 ≤ a → 2 ≤ 3 ^ a
  | 0, h => absurd h (by decide)
  | 1, _ => by decide
  | a + 2, _ => by
      have ih := pow3_ge_two (a + 1) (Nat.succ_le_succ (Nat.zero_le a))
      exact Nat.le_trans ih (Nat.le_mul_of_pos_right _ (by decide))

theorem musical_commas_exact_nonvanishing_zero_axioms :
    (3 ^ 12 - 2 ^ 19 = 7153 ∧ 3 ^ 12 ≠ 2 ^ 19) ∧
    (3 ^ 4 - 5 * 2 ^ 4 = 1 ∧ 3 ^ 4 ≠ 5 * 2 ^ 4) ∧
    (2 ^ 7 - 5 ^ 3 = 3 ∧ 2 ^ 7 ≠ 5 ^ 3) ∧
    (3 ^ 8 * 5 - 2 ^ 15 = 37 ∧ 3 ^ 8 * 5 ≠ 2 ^ 15) ∧
    (∀ a b : Nat, 1 ≤ a → 3 ^ a ≠ 2 ^ b) := by
  refine ⟨by decide, by decide, by decide, by decide, ?_⟩
  intro a b ha heq
  cases b with
  | zero =>
      have hge := pow3_ge_two a ha
      rw [heq] at hge
      exact absurd hge (by decide)
  | succ b' =>
      have hodd := pow3_isOdd a
      rw [heq, pow2_succ_isEven b'] at hodd
      cases hodd

-- ============================================================================
-- Theorem 5: Tempering Minimax Cycle Obstruction (L_inf and L_2 Cauchy-Schwarz)
-- ============================================================================

private theorem sum_linf_bound :
    ∀ (xs : List Int) (m : Int),
      (∀ e, e ∈ xs → -m ≤ e ∧ e ≤ m) →
      -(Int.ofNat xs.length * m) ≤ sumInt xs ∧ sumInt xs ≤ Int.ofNat xs.length * m
  | [], m, _ => by
      have hz : Int.ofNat 0 * m = 0 := Int.zero_mul m
      change -(Int.ofNat 0 * m) ≤ 0 ∧ 0 ≤ Int.ofNat 0 * m
      rw [hz, Int.neg_zero]
      exact ⟨Int.le_refl 0, Int.le_refl 0⟩
  | x :: xs, m, h => by
      have hx := h x List.mem_cons_self
      have ih := sum_linf_bound xs m (fun e he => h e (List.mem_cons_of_mem x he))
      have hcast : Int.ofNat (xs.length + 1) = Int.ofNat xs.length + 1 := rfl
      simp only [sumInt, List.length_cons]
      rw [hcast, Int.add_mul, Int.one_mul, Int.neg_add]
      exact ⟨by
        have := Int.add_le_add hx.1 ih.1
        rwa [Int.add_comm (-m)] at this,
      by
        have := Int.add_le_add hx.2 ih.2
        rwa [Int.add_comm m] at this⟩

private theorem diff_sq_sum_nonneg :
    ∀ (x : Int) (xs : List Int),
      0 ≤ Int.ofNat xs.length * (x * x) - 2 * x * sumInt xs + sumSqInt xs
  | _, [] => by simp [sumInt, sumSqInt]
  | x, y :: xs => by
      have ih := diff_sq_sum_nonneg x xs
      have hxy : 0 ≤ (x - y) * (x - y) := sq_nonneg (x - y)
      have hexp : (x - y) * (x - y) = x * x - 2 * x * y + y * y := by
        rw [Int.sub_eq_add_neg, sq_expand x (-y), Int.mul_neg x y, Int.mul_neg 2 (x * y),
            Int.neg_mul y (-y), Int.mul_neg y y, Int.neg_neg,
            Int.mul_assoc 2 x y, ← Int.sub_eq_add_neg]
      rw [hexp] at hxy
      have hsum := Int.add_nonneg hxy ih
      have hcast : Int.ofNat (xs.length + 1) = Int.ofNat xs.length + 1 := rfl
      simp only [List.length_cons, sumInt, sumSqInt]
      rw [hcast, Int.add_mul, Int.one_mul, Int.mul_add]
      have hrew : ∀ (p1 p2 p3 q1 q2 q3 : Int),
          (p1 - p2 + p3) + (q1 - q2 + q3) = (q1 + p1) - (p2 + q2) + (p3 + q3) := by
        intro p1 p2 p3 q1 q2 q3
        simp only [Int.sub_eq_add_neg, Int.neg_add, Int.add_assoc]
        calc p1 + (-p2 + (p3 + (q1 + (-q2 + q3))))
            = p1 + (q1 + (-p2 + (p3 + (-q2 + q3)))) := by
                congr 1; rw [Int.add_left_comm p3 q1, Int.add_left_comm (-p2) q1]
          _ = q1 + (p1 + (-p2 + (p3 + (-q2 + q3)))) := Int.add_left_comm p1 q1 _
          _ = q1 + (p1 + (-p2 + (-q2 + (p3 + q3)))) := by
                congr 1; congr 1; congr 1; rw [Int.add_left_comm p3 (-q2)]
      rwa [hrew (x * x) (2 * x * y) (y * y) (Int.ofNat xs.length * (x * x)) (2 * x * sumInt xs) (sumSqInt xs)] at hsum

private theorem cauchy_schwarz_sum_sq :
    ∀ (xs : List Int), sumInt xs * sumInt xs ≤ Int.ofNat xs.length * sumSqInt xs
  | [] => Int.le_refl 0
  | x :: xs => by
      have ih := cauchy_schwarz_sum_sq xs
      have hdiff := diff_sq_sum_nonneg x xs
      have hnonneg : sumInt xs * sumInt xs ≤
          Int.ofNat xs.length * sumSqInt xs + (Int.ofNat xs.length * (x * x) - 2 * x * sumInt xs + sumSqInt xs) := by
        have := Int.add_le_add ih hdiff
        rwa [Int.add_zero] at this
      have h_add_x := Int.add_le_add_left hnonneg (x * x + 2 * x * sumInt xs)
      have hlhs : (x * x + 2 * x * sumInt xs) + sumInt xs * sumInt xs = (x + sumInt xs) * (x + sumInt xs) := by
        rw [sq_expand x (sumInt xs), Int.mul_assoc 2 x (sumInt xs)]
      have hrhs :
          (x * x + 2 * x * sumInt xs) +
          (Int.ofNat xs.length * sumSqInt xs + (Int.ofNat xs.length * (x * x) - 2 * x * sumInt xs + sumSqInt xs)) =
          (Int.ofNat xs.length + 1) * (x * x + sumSqInt xs) := by
        rw [Int.add_mul, Int.mul_add, Int.one_mul]
        have hsimp : ∀ (a b c d e : Int),
            (a + b) + (c + (d - b + e)) = d + (c + (a + e)) := by
          intro a b c d e
          simp only [Int.sub_eq_add_neg, Int.add_assoc]
          have hc : b + (c + (d + (-b + e))) = c + (d + e) := by
            rw [Int.add_left_comm d (-b) e, Int.add_left_comm c (-b),
                ← Int.add_assoc b (-b), add_right_neg_i b, Int.zero_add]
          rw [hc, Int.add_left_comm a c (d + e), Int.add_left_comm a d e, Int.add_left_comm c d (a + e)]
        exact (hsimp (x * x) (2 * x * sumInt xs) (Int.ofNat xs.length * sumSqInt xs)
          (Int.ofNat xs.length * (x * x)) (sumSqInt xs)).trans (by rw [Int.add_assoc])
      rw [hlhs, hrhs] at h_add_x
      exact h_add_x

theorem tempering_minimax_cycle_obstruction
    (xs : List Int) (m : Int) (hbound : ∀ e, e ∈ xs → -m ≤ e ∧ e ≤ m) :
    (-(Int.ofNat xs.length * m) ≤ sumInt xs ∧ sumInt xs ≤ Int.ofNat xs.length * m) ∧
    (sumInt xs * sumInt xs ≤ Int.ofNat xs.length * sumSqInt xs) :=
  ⟨sum_linf_bound xs m hbound, cauchy_schwarz_sum_sq xs⟩

-- ============================================================================
-- Theorem 6: Projective P^1 Mobius-EML PGL_2 Composition & Cross-Ratio Invariance
-- ============================================================================

structure Mat2Z where
  a : Int
  b : Int
  c : Int
  d : Int
  deriving DecidableEq, Repr

structure ProjVec where
  u : Int
  v : Int
  deriving DecidableEq, Repr

namespace Mat2Z

def det (m : Mat2Z) : Int := m.a * m.d - m.b * m.c

def mul (p q : Mat2Z) : Mat2Z :=
  ⟨p.a * q.a + p.b * q.c, p.a * q.b + p.b * q.d,
   p.c * q.a + p.d * q.c, p.c * q.b + p.d * q.d⟩

def act (m : Mat2Z) (p : ProjVec) : ProjVec :=
  ⟨m.a * p.u + m.b * p.v, m.c * p.u + m.d * p.v⟩

def plucker (p q : ProjVec) : Int := p.u * q.v - p.v * q.u

private theorem entry_assoc (p1 p2 q1 q2 q3 q4 r1 r2 : Int) :
    (p1 * q1 + p2 * q3) * r1 + (p1 * q2 + p2 * q4) * r2 =
      p1 * (q1 * r1 + q2 * r2) + p2 * (q3 * r1 + q4 * r2) := by
  rw [Int.add_mul, Int.add_mul, Int.mul_add, Int.mul_add,
      Int.mul_assoc, Int.mul_assoc, Int.mul_assoc, Int.mul_assoc]
  exact add_four_comm_mid _ _ _ _

theorem mul_assoc (p q r : Mat2Z) : mul (mul p q) r = mul p (mul q r) := by
  cases p; cases q; cases r
  unfold mul
  dsimp
  congr 1
  · exact entry_assoc _ _ _ _ _ _ _ _
  · exact entry_assoc _ _ _ _ _ _ _ _
  · exact entry_assoc _ _ _ _ _ _ _ _
  · exact entry_assoc _ _ _ _ _ _ _ _

private theorem cauchy_binet_2x2 (a b c d e f g h : Int) :
    (a * e + b * g) * (c * f + d * h) - (a * f + b * h) * (c * e + d * g) =
      (a * d - b * c) * (e * h - f * g) := by
  have hl : (a * e + b * g) * (c * f + d * h) - (a * f + b * h) * (c * e + d * g) =
      (a * d * e * h - a * d * f * g) + (b * c * f * g - b * c * e * h) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add,
        Int.add_mul, Int.mul_add, Int.mul_add]
    have t1 : a * e * (c * f) = a * f * (c * e) := by
      rw [Int.mul_assoc a e, Int.mul_left_comm e c f, ← Int.mul_assoc a c,
          Int.mul_assoc a f, Int.mul_left_comm f c e, ← Int.mul_assoc a c,
          Int.mul_comm e f]
    have t2 : b * g * (d * h) = b * h * (d * g) := by
      rw [Int.mul_assoc b g, Int.mul_left_comm g d h, ← Int.mul_assoc b d,
          Int.mul_assoc b h, Int.mul_left_comm h d g, ← Int.mul_assoc b d,
          Int.mul_comm g h]
    have t3 : a * e * (d * h) = a * d * e * h := by
      rw [Int.mul_assoc a e, Int.mul_left_comm e d h, ← Int.mul_assoc a d, ← Int.mul_assoc (a * d)]
    have t4 : a * f * (d * g) = a * d * f * g := by
      rw [Int.mul_assoc a f, Int.mul_left_comm f d g, ← Int.mul_assoc a d, ← Int.mul_assoc (a * d)]
    have t5 : b * g * (c * f) = b * c * f * g := by
      rw [Int.mul_assoc b g, Int.mul_left_comm g c f, ← Int.mul_assoc b c, Int.mul_comm g f,
          ← Int.mul_assoc (b * c)]
    have t6 : b * h * (c * e) = b * c * e * h := by
      rw [Int.mul_assoc b h, Int.mul_left_comm h c e, ← Int.mul_assoc b c, Int.mul_comm h e,
          ← Int.mul_assoc (b * c)]
    rw [t1, t2, t3, t4, t5, t6]
    have hc8 : ∀ (x1 x2 x3 x4 x5 x6 : Int),
        ((x1 + x2) + (x3 + x4)) - ((x1 + x5) + (x6 + x4)) = (x2 - x5) + (x3 - x6) := by
      intro x1 x2 x3 x4 x5 x6
      simp only [Int.sub_eq_add_neg, Int.neg_add, Int.add_assoc]
      calc x1 + (x2 + (x3 + (x4 + (-x1 + (-x5 + (-x6 + -x4))))))
          = x1 + (-x1 + (x2 + (x3 + (x4 + (-x4 + (-x5 + -x6)))))) := by
              congr 1
              rw [Int.add_left_comm x4 (-x1), Int.add_left_comm x3 (-x1), Int.add_left_comm x2 (-x1)]
              congr 1; congr 1; congr 1
              rw [Int.add_left_comm (-x5) (-x6), Int.add_comm (-x5) (-x4),
                  Int.add_left_comm (-x6) (-x4), Int.add_comm (-x6) (-x5)]
        _ = x2 + (x3 + (-x5 + -x6)) := by
              rw [← Int.add_assoc x1 (-x1), add_right_neg_i x1, Int.zero_add,
                  ← Int.add_assoc x4 (-x4), add_right_neg_i x4, Int.zero_add]
        _ = x2 + (-x5 + (x3 + -x6)) := by
              congr 1; exact Int.add_left_comm x3 (-x5) (-x6)
    exact hc8 (a * f * (c * e)) (a * d * e * h) (b * c * f * g) (b * h * (d * g))
              (a * d * f * g) (b * c * e * h)
  have hr : (a * d - b * c) * (e * h - f * g) =
      (a * d * e * h - a * d * f * g) + (b * c * f * g - b * c * e * h) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub,
        ← Int.mul_assoc (a * d) e h, ← Int.mul_assoc (a * d) f g,
        ← Int.mul_assoc (b * c) e h, ← Int.mul_assoc (b * c) f g]
    simp only [Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg, Int.add_assoc]
    rw [Int.add_comm (-(b * c * e * h)) (b * c * f * g)]
  rw [hl, hr]

theorem det_mul (p q : Mat2Z) : det (mul p q) = det p * det q := by
  unfold det mul
  dsimp
  exact cauchy_binet_2x2 p.a p.b p.c p.d q.a q.b q.c q.d

theorem plucker_covariant (m : Mat2Z) (p q : ProjVec) :
    plucker (act m p) (act m q) = det m * plucker p q := by
  unfold plucker act det
  dsimp
  rw [Int.mul_comm (m.c * p.u + m.d * p.v) (m.a * q.u + m.b * q.v),
      Int.mul_comm p.v q.u]
  exact cauchy_binet_2x2 m.a m.b m.c m.d p.u q.u p.v q.v

end Mat2Z

def crNum (p1 p2 p3 p4 : ProjVec) : Int := Mat2Z.plucker p1 p3 * Mat2Z.plucker p2 p4
def crDen (p1 p2 p3 p4 : ProjVec) : Int := Mat2Z.plucker p2 p3 * Mat2Z.plucker p1 p4

theorem projective_mobius_pgl2_composition_and_cross_ratio_invariance
    (m : Mat2Z) (p1 p2 p3 p4 : ProjVec) :
    (∀ A B C : Mat2Z, Mat2Z.mul (Mat2Z.mul A B) C = Mat2Z.mul A (Mat2Z.mul B C)) ∧
    (∀ A B : Mat2Z, Mat2Z.det (Mat2Z.mul A B) = Mat2Z.det A * Mat2Z.det B) ∧
    (crNum (Mat2Z.act m p1) (Mat2Z.act m p2) (Mat2Z.act m p3) (Mat2Z.act m p4) =
      (Mat2Z.det m * Mat2Z.det m) * crNum p1 p2 p3 p4) ∧
    (crDen (Mat2Z.act m p1) (Mat2Z.act m p2) (Mat2Z.act m p3) (Mat2Z.act m p4) =
      (Mat2Z.det m * Mat2Z.det m) * crDen p1 p2 p3 p4) ∧
    (Mat2Z.mul ⟨1, 1, 0, 1⟩ ⟨1, 0, 1, 1⟩ ≠ Mat2Z.mul ⟨1, 0, 1, 1⟩ ⟨1, 1, 0, 1⟩) := by
  refine ⟨Mat2Z.mul_assoc, Mat2Z.det_mul, ?_, ?_, by decide⟩
  · unfold crNum
    rw [Mat2Z.plucker_covariant, Mat2Z.plucker_covariant,
        Int.mul_assoc (Mat2Z.det m), Int.mul_left_comm (Mat2Z.plucker p1 p3) (Mat2Z.det m),
        ← Int.mul_assoc (Mat2Z.det m)]
  · unfold crDen
    rw [Mat2Z.plucker_covariant, Mat2Z.plucker_covariant,
        Int.mul_assoc (Mat2Z.det m), Int.mul_left_comm (Mat2Z.plucker p2 p3) (Mat2Z.det m),
        ← Int.mul_assoc (Mat2Z.det m)]

-- ============================================================================
-- Theorem 7: Cycle Coboundary Telescoping & 3-Cycle Hodge Pythagoras Witness
-- ============================================================================

def openChainSum : Int → List Int → Int
  | _, [] => 0
  | prev, y :: rest => (y - prev) + openChainSum y rest

def lastVal : Int → List Int → Int
  | prev, [] => prev
  | _, y :: rest => lastVal y rest

theorem openChainSum_telescope :
    ∀ (prev : Int) (rest : List Int),
      openChainSum prev rest = lastVal prev rest - prev
  | prev, [] => by simp [openChainSum, lastVal]
  | prev, y :: rest => by
      have ih := openChainSum_telescope y rest
      simp only [openChainSum, lastVal, ih]
      rw [Int.add_comm (y - prev) (lastVal y rest - y)]
      exact sub_add_sub_cancel_i (lastVal y rest) y prev

theorem cycle_coboundary_orthogonality_and_hodge_certificate
    (v0 : Int) (rest : List Int) :
    (openChainSum v0 rest + (v0 - lastVal v0 rest) = 0) ∧
    (let w0 := (2 : Int); let w1 := (-1 : Int); let w2 := (2 : Int)
     let g0 := (1 : Int); let g1 := (-2 : Int); let g2 := (1 : Int)
     let c0 := (1 : Int); let c1 := (1 : Int); let c2 := (1 : Int)
     w0 = g0 + c0 ∧ w1 = g1 + c1 ∧ w2 = g2 + c2 ∧
     g0 + g1 + g2 = 0 ∧
     g0 * c0 + g1 * c1 + g2 * c2 = 0 ∧
     w0 * w0 + w1 * w1 + w2 * w2 =
       (g0 * g0 + g1 * g1 + g2 * g2) + (c0 * c0 + c1 * c1 + c2 * c2)) := by
  refine ⟨?_, by decide⟩
  rw [openChainSum_telescope v0 rest, sub_add_sub_cancel_i, Int.sub_self]

-- ============================================================================
-- Theorem 8: Log-Exp Adapter Conjugacy & Phase 5 Guardrails (ZERO AXIOMS!)
-- ============================================================================

structure Phase5Guardrails where
  p_vs_np_claim_is_none : Bool
  claims_ecdlp_broken : Bool
  implements_key_recovery : Bool
  bank2_promoted_to_bank1 : Bool
  coherence_equals_truth : Bool
  ratio_fit_is_chern_invariant : Bool
  deriving DecidableEq, Repr

def canonicalPhase5Guardrails : Phase5Guardrails :=
  ⟨true, false, false, false, false, false⟩

theorem phase5_closure_musical_torus_epistemic_guardrails_zero_axioms
    {G H : Type} (mul : G → G → G) (add : H → H → H)
    (logMap : G → H) (expMap : H → G)
    (h_hom : ∀ a b : G, logMap (mul a b) = add (logMap a) (logMap b))
    (h_inv : ∀ x : G, expMap (logMap x) = x) :
    (∀ a b : G, expMap (add (logMap a) (logMap b)) = mul a b) ∧
    canonicalPhase5Guardrails.p_vs_np_claim_is_none = true ∧
    canonicalPhase5Guardrails.claims_ecdlp_broken = false ∧
    canonicalPhase5Guardrails.implements_key_recovery = false ∧
    canonicalPhase5Guardrails.bank2_promoted_to_bank1 = false ∧
    canonicalPhase5Guardrails.coherence_equals_truth = false ∧
    canonicalPhase5Guardrails.ratio_fit_is_chern_invariant = false := by
  refine ⟨?_, rfl, rfl, rfl, rfl, rfl, rfl⟩
  intro a b
  rw [← h_hom a b, h_inv (mul a b)]

-- Axiom footprint audit
#print axioms oph_laplacian_kernel_exact_intersection
#print axioms oph_spectral_bottleneck_inequality
#print axioms complementary_views_collapse_kernel_and_shared_blind_counterexample
#print axioms musical_commas_exact_nonvanishing_zero_axioms
#print axioms tempering_minimax_cycle_obstruction
#print axioms projective_mobius_pgl2_composition_and_cross_ratio_invariance
#print axioms cycle_coboundary_orthogonality_and_hodge_certificate
#print axioms phase5_closure_musical_torus_epistemic_guardrails_zero_axioms

end ProjectPlatoPhase5Closure
