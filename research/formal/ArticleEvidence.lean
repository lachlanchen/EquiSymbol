import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

/-!
Prediction error and evidence retrieval. Fix all local scores and
all document vectors. A missed relevant field is a system of joint
inequalities, one for each of its pieces, against one distractor piece.
No independence between pieces, fields or directions is assumed.
-/

noncomputable section
open Finset
namespace EquiSymbol.ArticleEvidence

variable {D A : Type} [Fintype D] [Fintype A]

def dot (x y : D → ℝ) := ∑ j, x j * y j
def sq (x : D → ℝ) := ∑ j, (x j)^2
def gap (a : A → ℝ) (v : A → D → ℝ) (q : D → ℝ) (i : A) :=
  a i + dot q (v i)
def rest (v : A → D → ℝ) (t : D → ℝ) (w : A → ℝ) :=
  fun j => t j - ∑ i, w i * v i j
def bound (a : A → ℝ) (v : A → D → ℝ) (t : D → ℝ) (w : A → ℝ) :=
  Real.sqrt (sq (rest v t w)) - ∑ i, w i * a i

theorem ball (x y : D → ℝ) (hx : sq x ≤ 1) : dot x y ≤ Real.sqrt (sq y) := by
  have h : (dot x y)^2 ≤ sq x * sq y :=
    sum_mul_sq_le_sq_mul_sq univ x y
  have hy : 0 ≤ sq y := sum_nonneg fun j _ => sq_nonneg (y j)
  have hh := h.trans (mul_le_mul_of_nonneg_right hx hy)
  rw [one_mul] at hh
  exact le_trans (le_abs_self _) (by rw [← Real.sqrt_sq_eq_abs]; exact Real.sqrt_le_sqrt hh)

/-- The weighted sum of the rival's necessary inequalities is exactly
the difference between its proposed dual bound and a single inner product. -/
theorem decompose (a : A → ℝ) (v : A → D → ℝ) (q t : D → ℝ) (w : A → ℝ) :
    dot q t = dot q (rest v t w) - (∑ i, w i * a i) + ∑ i, w i * gap a v q i := by
  unfold dot rest gap
  simp only [dot, mul_add, mul_sub, sum_add_distrib, sum_sub_distrib, mul_sum]
  have h : ∑ j, ∑ i, q j * (w i * v i j) = ∑ i, ∑ j, w i * (q j * v i j) := by
    rw [sum_comm]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  rw [h]
  ring

theorem rival (a : A → ℝ) (v : A → D → ℝ) (q t : D → ℝ) (w : A → ℝ)
    (hq : sq q ≤ 1) (hw : ∀ i, 0 ≤ w i) (loses : ∀ i, gap a v q i ≤ 0) :
    dot q t ≤ bound a v t w := by
  have h : (∑ i, w i * gap a v q i) ≤ 0 :=
    sum_nonpos fun i _ => mul_nonpos_of_nonneg_of_nonpos (hw i) (loses i)
  rw [decompose a v q t w]
  unfold bound
  linarith [ball q (rest v t w) hq]

theorem loss_floor (a : A → ℝ) (v : A → D → ℝ) (q t : D → ℝ) (w : A → ℝ)
    (hq : sq q ≤ 1) (hw : ∀ i, 0 ≤ w i) (loses : ∀ i, gap a v q i ≤ 0) :
    1 - bound a v t w ≤ 1 - dot q t :=
  sub_le_sub_left (rival a v q t w hq hw loses) 1

theorem best_alignment (a : A → ℝ) (v : A → D → ℝ) (q t : D → ℝ) (w : A → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hq : sq q ≤ 1) (feasible : ∀ i, gap a v q i ≤ 0)
    (tight : dot q (rest v t w) = Real.sqrt (sq (rest v t w)))
    (comp : ∀ i, w i * gap a v q i = 0) :
    dot q t = bound a v t w ∧
    (∀ z, sq z ≤ 1 → (∀ i, gap a v z i ≤ 0) → dot z t ≤ dot q t) ∧
    (∀ b, (∀ i, 0 ≤ b i) → bound a v t w ≤ bound a v t b) := by
  have e : dot q t = bound a v t w := by
    rw [decompose a v q t w, tight, sum_eq_zero (fun i _ => comp i), add_zero]
    rfl
  refine ⟨e, ?_, ?_⟩
  · intro z hz h
    rw [e]
    exact rival a v z t w hz hw h
  · intro b hb
    rw [← e]
    exact rival a v q t b hq hb feasible

def logit {P : Type} (b : P → ℝ) (d : P → D → ℝ) (q : D → ℝ) (x : P) :=
  b x + 3 * dot q (d x)

omit [Fintype A] in
theorem logit_gap {P : Type} (b : P → ℝ) (d : P → D → ℝ) (q : D → ℝ)
    (pos : A → P) (x : P) (i : A) :
    logit b d q (pos i) - logit b d q x =
      gap (fun j => b (pos j) - b x)
        (fun j k => 3 * (d (pos j) k - d x k)) q i := by
  have h : dot q (fun k => 3 * (d (pos i) k - d x k)) =
      3 * (dot q (d (pos i)) - dot q (d x)) := by
    unfold dot
    rw [← sum_sub_distrib, mul_sum]
    exact sum_congr rfl fun k _ => by ring
  unfold logit gap
  rw [h]
  ring

omit [Fintype A] in
/-- A local preference which survives every possible latent query. -/
theorem anchored (a : A → ℝ) (v : A → D → ℝ) (q : D → ℝ) (i : A)
    (hq : sq q ≤ 1) (ha : Real.sqrt (sq (v i)) < a i) :
    0 < gap a v q i := by
  have e : dot (fun j => -q j) (v i) = -dot q (v i) := by
    simp [dot, neg_mul, sum_neg_distrib]
  have h := ball (fun j => -q j) (v i) (by simpa [sq] using hq)
  rw [e] at h
  unfold gap
  linarith

variable {P F : Type} [DecidableEq F]

/-- A hit is guaranteed for the first k *fields*, even when a single
field was cut many times. The statement tolerates arbitrary tie breaking
among the k strongest fields. 'repr' chooses a best piece in each field.
'strict' is the weak comparison with the omitted relevant pieces. -/
theorem top_fields (good shown risk : Finset F)
    (repr : F → P) (a : P → A → ℝ) (v : P → A → D → ℝ)
    (q t : D → ℝ) (hq : sq q ≤ 1)
    (strict : ∀ f ∈ shown, Disjoint good shown → ∀ i, gap (a (repr f)) (v (repr f)) q i ≤ 0)
    (cert : ∀ f ∈ shown, f ∉ good → f ∉ risk →
        (∃ i, Real.sqrt (sq (v (repr f) i)) < a (repr f) i) ∨
        (∃ w, (∀ i, 0 ≤ w i) ∧ bound (a (repr f)) (v (repr f)) t w < dot q t))
    (small : risk.card < shown.card) :
    ∃ f, f ∈ shown ∧ f ∈ good := by
  by_contra h
  have hd : Disjoint good shown := disjoint_left.mpr fun {f} hf hg => h ⟨f,hg,hf⟩
  have sub : shown ⊆ risk := by
    intro f hf
    by_contra hr
    have all := strict f hf hd
    rcases cert f hf (fun hg => h ⟨f,hf,hg⟩) hr with ⟨i,hi⟩ | ⟨w,hw,hb⟩
    · exact (not_lt_of_ge (all i)) (anchored _ _ _ _ hq hi)
    · exact (not_lt_of_ge (rival _ _ _ _ _ hq hw all)) hb
  exact (not_le_of_gt small) (card_le_card sub)

end EquiSymbol.ArticleEvidence
