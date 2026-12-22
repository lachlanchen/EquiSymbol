import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
Multiple visual cues on one fixed photograph. The latent variable is a
site in the visual reader. The cue alphabets are finite observations, not
necessarily words. No independence is assumed in the penalty identity.
-/
noncomputable section
open Real Finset
namespace EquiSymbol.ConditionalInk

variable {I A B : Type} [Fintype I] [Fintype A] [Fintype B]

def term (x y : ℝ) : ℝ := x * log (x / y)

theorem gap {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    x - y ≤ term x y := by
  have h := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos hy hx)) hx.le
  rw [mul_sub, mul_div_cancel₀ _ hx.ne', mul_one, Real.log_div hy.ne' hx.ne'] at h
  rw [term, Real.log_div hx.ne' hy.ne']
  linarith

theorem entry {x y a b : ℝ} (hx : 0 < x) (hy : 0 < y)
    (ha : 0 < a) (hb : 0 < b) :
    a * term (x/a) (y/b) = term x y - x * log (a/b) := by
  unfold term
  rw [← mul_assoc, mul_div_cancel₀ _ ha.ne',
      Real.log_div (div_pos hx ha).ne' (div_pos hy hb).ne',
      Real.log_div hx.ne' ha.ne', Real.log_div hy.ne' hb.ne',
      Real.log_div hx.ne' hy.ne', Real.log_div ha.ne' hb.ne']
  ring

theorem conditional_nonneg (x y : I → ℝ)
    (hx : ∀ i, 0 < x i) (hy : ∀ i, 0 < y i)
    (a b : ℝ) (ha : 0 < a) (hb : 0 < b)
    (ax : ∑ i, x i = a) (byy : ∑ i, y i = b) :
    0 ≤ a * ∑ i, term (x i/a) (y i/b) := by
  apply mul_nonneg ha.le
  calc
    0 = ∑ i, (x i / a - y i / b) := by
      rw [sum_sub_distrib, ← sum_div, ← sum_div, ax, byy, div_self ha.ne', div_self hb.ne', sub_self]
    _ ≤ _ := sum_le_sum fun i _ => gap (div_pos (hx i) ha) (div_pos (hy i) hb)

structure Scene (I A B : Type) [Fintype I] [Fintype A] [Fintype B] where
  p : I → A → B → ℝ
  positive : ∀ i a b, 0 < p i a b
  unit : ∑ a, ∑ b, ∑ i, p i a b = 1

namespace Scene

variable (s : Scene I A B)

def left (i : I) (a : A) := ∑ b, s.p i a b
def right (i : I) (b : B) := ∑ a, s.p i a b
def blank (i : I) := ∑ a, s.left i a
def product (i : I) (a : A) (b : B) := s.left i a * s.right i b / s.blank i
def seen (a : A) (b : B) := ∑ i, s.p i a b
def norm (a : A) (b : B) := ∑ i, s.product i a b
def excess := ∑ a, ∑ b, s.seen a b *
    ∑ i, term (s.p i a b / s.seen a b) (s.product i a b / s.norm a b)
def dependence := ∑ a, ∑ b, ∑ i, term (s.p i a b) (s.product i a b)
def mismatch := ∑ a, ∑ b, term (s.seen a b) (s.norm a b)

theorem left_pos [Nonempty B] (i : I) (a : A) : 0 < s.left i a :=
  sum_pos (fun b _ => s.positive i a b) univ_nonempty
theorem right_pos [Nonempty A] (i : I) (b : B) : 0 < s.right i b :=
  sum_pos (fun a _ => s.positive i a b) univ_nonempty
variable [Nonempty A] [Nonempty B]

theorem blank_pos (i : I) : 0 < s.blank i :=
  sum_pos (fun a _ => s.left_pos i a) univ_nonempty
theorem product_pos (i : I) (a : A) (b : B) : 0 < s.product i a b :=
  div_pos (mul_pos (s.left_pos i a) (s.right_pos i b)) (s.blank_pos i)
omit [Nonempty A] [Nonempty B] in
theorem seen_pos [Nonempty I] (a : A) (b : B) : 0 < s.seen a b :=
  sum_pos (fun i _ => s.positive i a b) univ_nonempty
variable [Nonempty I]

theorem norm_pos (a : A) (b : B) : 0 < s.norm a b :=
  sum_pos (fun i _ => s.product_pos i a b) univ_nonempty

omit [Nonempty I] in
theorem preserve_left (i : I) (a : A) :
    ∑ b, s.product i a b = s.left i a := by
  have h : ∑ b, s.right i b = s.blank i := by
    unfold right blank left
    rw [sum_comm]
  unfold product
  rw [← sum_div, ← mul_sum, h, mul_div_cancel_right₀ _ (s.blank_pos i).ne']

omit [Nonempty I] in
theorem preserve_right (i : I) (b : B) :
    ∑ a, s.product i a b = s.right i b := by
  unfold product
  rw [← sum_div, ← sum_mul, show ∑ a, s.left i a = s.blank i from rfl,
      mul_div_cancel_left₀ _ (s.blank_pos i).ne']

omit [Nonempty I] in
theorem preserve_pair_mass (a : A) :
    ∑ b, s.norm a b = ∑ b, s.seen a b := by
  unfold norm seen
  rw [sum_comm, sum_comm (s := (univ : Finset B)) (t := (univ : Finset I)) (f := fun b i => s.p i a b)]
  exact sum_congr rfl fun i _ => s.preserve_left i a

omit [Nonempty I] in
theorem unit_product : ∑ a, ∑ b, s.norm a b = 1 := by
  simp_rw [s.preserve_pair_mass]
  exact s.unit

theorem local_regret (a : A) (b : B) :
    s.seen a b * (∑ i, term (s.p i a b / s.seen a b)
      (s.product i a b / s.norm a b)) =
      (∑ i, term (s.p i a b) (s.product i a b)) - term (s.seen a b) (s.norm a b) := by
  rw [mul_sum]
  calc
    _ = ∑ i, (term (s.p i a b) (s.product i a b) -
        s.p i a b * log (s.seen a b / s.norm a b)) :=
      sum_congr rfl fun i _ => entry (s.positive i a b) (s.product_pos i a b)
        (s.seen_pos a b) (s.norm_pos a b)
    _ = _ := by rw [sum_sub_distrib, ← sum_mul]; rfl

/-- True average log-loss penalty = conditional cue dependence minus
the KL discrepancy of the induced joint observations. -/
theorem identity : s.excess = s.dependence - s.mismatch := by
  unfold excess dependence mismatch
  simp_rw [s.local_regret, sum_sub_distrib]

theorem unavoidable : 0 ≤ s.excess := by
  exact sum_nonneg fun a _ => sum_nonneg fun b _ => conditional_nonneg
    (fun i => s.p i a b) (fun i => s.product i a b)
    (fun i => s.positive i a b) (fun i => s.product_pos i a b)
    (s.seen a b) (s.norm a b) (s.seen_pos a b) (s.norm_pos a b) rfl rfl

theorem cost_bound : s.excess ≤ s.dependence := by
  apply s.identity.le.trans
  apply sub_le_self
  have h : 0 ≤ s.mismatch := by
    apply sum_nonneg
    intro a _
    calc
      0 = ∑ b, (s.seen a b - s.norm a b) := by rw [sum_sub_distrib,s.preserve_pair_mass,sub_self]
      _ ≤ _ := sum_le_sum fun b _ => gap (s.seen_pos a b) (s.norm_pos a b)
  exact h

end Scene

namespace Scene
variable (s : Scene I A B)
variable [Nonempty I] [Nonempty A] [Nonempty B]

def jointCue (i : I) (a : A) (b : B) :=
  (s.left i a / (∑ j, s.left j a)) * (s.right i b / (∑ j, s.right j b)) / s.blank i

omit [Nonempty I] [Nonempty A] [Nonempty B] in
theorem correction (i : I) (a : A) (b : B) :
    s.jointCue i a b = s.product i a b / ((∑ j, s.left j a) * (∑ j, s.right j b)) := by
  unfold jointCue product
  rw [div_mul_div_comm, div_right_comm]

theorem posterior (i : I) (a : A) (b : B) :
    s.jointCue i a b / (∑ j, s.jointCue j a b) = s.product i a b / s.norm a b := by
  simp_rw [s.correction]
  have hl : 0 < ∑ j, s.left j a := sum_pos (fun j _ => s.left_pos j a) univ_nonempty
  have hr : 0 < ∑ j, s.right j b := sum_pos (fun j _ => s.right_pos j b) univ_nonempty
  rw [←sum_div, div_div_div_cancel_right₀ (mul_pos hl hr).ne']
  rfl

theorem independent (h : ∀ i a b, s.p i a b * s.blank i = s.left i a * s.right i b)
    (i : I) (a : A) (b : B) :
    s.jointCue i a b / (∑ j, s.jointCue j a b) = s.p i a b / s.seen a b := by
  have e (j : I) : s.product j a b = s.p j a b :=
    (div_eq_iff (s.blank_pos j).ne').mpr (h j a b).symm
  rw [s.posterior]
  unfold norm seen
  simp_rw [e]

/-- Residual left after combining ideal single-cue logits. -/
def interaction (i : I) (a : A) (b : B) :=
  log ((s.p i a b * s.blank i) / (s.left i a * s.right i b))

omit [Nonempty I] in
theorem reconstruct (i : I) (a : A) (b : B) :
    log (s.p i a b) = log (s.left i a) + log (s.right i b) - log (s.blank i)
      + s.interaction i a b := by
  have hp := (s.positive i a b).ne'
  have hl := (s.left_pos i a).ne'
  have hr := (s.right_pos i b).ne'
  have hb := (s.blank_pos i).ne'
  rw [interaction, log_div (mul_ne_zero hp hb) (mul_ne_zero hl hr),
    log_mul hp hb,log_mul hl hr]
  ring

/- Unknown cue dependence and errors in the individual fields can cost
at most their combined log-odds oscillation in a pairwise comparison. -/
omit [Nonempty I] in
theorem margin (L R U : I → ℝ) (i j : I) (a : A) (b : B)
    (l r u d : ℝ)
    (hl : L i - L j - (log (s.left i a) - log (s.left j a)) ≤ l)
    (hr : R i - R j - (log (s.right i b) - log (s.right j b)) ≤ r)
    (hu : log (s.blank i) - log (s.blank j) - (U i - U j) ≤ u)
    (hd : s.interaction j a b - s.interaction i a b ≤ d)
    (gap : l+r+u+d < (L i + R i - U i) - (L j + R j - U j)) :
    s.p j a b < s.p i a b := by
  apply (Real.log_lt_log_iff (s.positive j a b) (s.positive i a b)).mp
  linarith only [hl,hr,hu,hd,gap,s.reconstruct i a b,s.reconstruct j a b]

end Scene

section
variable {S : Type}

def score (raw base : S → ℝ) (t : ℝ) (i : S) := raw i - t * base i

/-- The gap test is necessary and sufficient for strict dominance
over an interval of prior corrections and simultaneous errors at every site. -/
theorem sharp (raw base radius : S → ℝ) (h : ∀ i, 0 ≤ radius i) (i : S) :
    (∀ t : ℝ, 0 ≤ t → t ≤ 1 →
      ∀ e : S → ℝ, (∀ j, |e j| ≤ radius j) →
      ∀ j, j ≠ i → score raw base t j + e j < score raw base t i + e i)
    ↔ (∀ j, j ≠ i →
        raw j + radius j < raw i - radius i ∧
        raw j - base j + radius j < raw i - base i - radius i) := by
  classical
  constructor
  · intro hyp j hj
    let e : S → ℝ := fun k => if k = i then -radius i else radius k
    have b (k : S) : |e k| ≤ radius k := by
      by_cases eq : k = i
      · subst k
        simp [e,abs_of_nonneg (h i)]
      · simp [e,eq,abs_of_nonneg (h k)]
    have low := hyp 0 le_rfl zero_le_one e b j hj
    have high := hyp 1 zero_le_one le_rfl e b j hj
    simp only [e,hj,if_false,if_true,score] at high low
    constructor <;> linarith
  · intro hyp t t0 t1 e he j hj
    obtain ⟨a,b⟩ := hyp j hj
    have l := (abs_le.mp (he i)).1
    have r := (abs_le.mp (he j)).2
    unfold score
    by_cases ht : t = 0
    · rw [ht]
      linarith only [l,r,a]
    · linarith only [l,r,
         mul_le_mul_of_nonneg_left a.le (sub_nonneg.mpr t1),
         mul_lt_mul_of_pos_left b (lt_of_le_of_ne t0 (Ne.symm ht))]
end
end EquiSymbol.ConditionalInk
