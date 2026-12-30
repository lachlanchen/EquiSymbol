import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-!
Fix the visual question(s), page and trained state. Only the preceding
distribution of attention is allowed to vary. The finite index sets may be
of different sizes for each page. No exchangeability of positions is needed.
-/

noncomputable section
namespace EquiSymbol.TurnAttention
open Finset
variable {I A : Type} [Fintype I]

def law (p : I → ℝ) : Prop := (∀ j, 0 ≤ p j) ∧ ∑ j, p j = 1

def score (p x : I → ℝ) : ℝ := ∑ j, p j * x j

def point [DecidableEq I] (i : I) (j : I) : ℝ := if j=i then 1 else 0

theorem point_law [DecidableEq I] (i : I) : law (point i) := by
  constructor
  · intro j
    unfold point
    split <;> simp
  · simp [point]

theorem point_score [DecidableEq I] (i : I) (x : I → ℝ) :
    score (point i) x = x i := by simp [score, point]

theorem between {p x : I → ℝ} (hp : law p) {a b : ℝ}
    (h : ∀ i, a ≤ x i ∧ x i ≤ b) : a ≤ score p x ∧ score p x ≤ b := by
  have aux (c : ℝ) : ∑ i, p i*c = c := by rw [← sum_mul, hp.2, one_mul]
  exact ⟨(aux a).ge.trans (sum_le_sum fun i _ =>
    mul_le_mul_of_nonneg_left (h i).1 (hp.1 i)),
    (sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h i).2 (hp.1 i)).trans (aux b).le⟩

/-- Coefficients of one page action. u represents the uniform law.
For a bank row, k is constant. -/
def coefficient (u k : I → ℝ) (w : ℝ) (i : I) := w * k i / score u k

theorem normalized (p u k : I → ℝ) (w : ℝ) :
    score p (coefficient u k w) = w * score p k / score u k := by
  unfold coefficient
  unfold score
  rw [mul_sum, Finset.sum_div]
  exact sum_congr rfl fun i _ => by ring

theorem neutral (u k : I → ℝ) (w : ℝ) (h : 0 < score u k) :
    score u (coefficient u k w) = w := by
  rw [normalized, mul_div_cancel_right₀ _ h.ne']

theorem no_location {p u : I → ℝ} (hp : law p) (hu : law u) (w : ℝ) :
    score p (coefficient u (fun _ => 1) w) = w := by
  rw [normalized]
  simp [score, hp.2, hu.2]

theorem same_start {x y r z : ℝ} (h : 0 < r) (hz : 0 < z) :
    x*r/z ≤ y*r/z ↔ x ≤ y := by
  rw [div_le_div_right hz, mul_le_mul_right h]

theorem pooling (p : I → ℝ) (x y : I → ℝ) :
    score p (fun i => x i-y i) = score p x - score p y := by
  simp only [score, mul_sub, sum_sub_distrib]

/-- The worst prior is attained at a point. A comparison at all point
masses is necessary as well as sufficient, despite normalization. -/
theorem dominates (x y : I → ℝ) :
    (∀ p : I → ℝ, law p → score p x ≤ score p y) ↔ ∀ i, x i ≤ y i := by
  classical
  constructor
  · intro h i
    simpa only [point_score] using h (point i) (point_law i)
  · intro h p hp
    exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h i) (hp.1 i)

theorem all_actions (x : A → I → ℝ) (a : A) :
    (∀ p : I → ℝ, law p → ∀ b, score p (x b) ≤ score p (x a)) ↔
    (∀ i b, x b i ≤ x a i) := by
  exact ⟨fun h i b => (dominates _ _).mp (fun p hp => h p hp b) i,
    fun h p hp b => (dominates _ _).mpr (fun i => h i b) p hp⟩

/-- Only one representative per constant run of the two kernels is needed. -/
theorem representatives {x y : I → ℝ} {s : Set I}
    (rep : ∀ i, ∃ j ∈ s, x i=x j ∧ y i=y j)
    (h : ∀ j ∈ s, x j ≤ y j) :
    ∀ p : I → ℝ, law p → score p x ≤ score p y := by
  apply (dominates _ _).mpr
  intro i
  obtain ⟨j,hj,e,f⟩ := rep i
  rw [e,f]
  exact h j hj

def variation (p q : I → ℝ) : ℝ := (∑ i, |p i-q i|)/2

theorem variation_bound {p q x : I → ℝ} (hp : law p) (hq : law q)
    {a b : ℝ} (h : ∀ i, a ≤ x i ∧ x i ≤ b) :
    |score p x-score q x| ≤ variation p q * (b-a) := by
  let m := (a+b)/2
  have sum0 : ∑ i, (p i-q i)*m = 0 := by
    rw [← sum_mul, sum_sub_distrib, hp.2, hq.2, sub_self, zero_mul]
  have he : score p x-score q x = ∑ i, (p i-q i)*(x i-m) := by
    simp only [mul_sub, sum_sub_distrib]
    rw [sum0, sub_zero]
    simp only [score, sub_mul, sum_sub_distrib]
  rw [he]
  refine (abs_sum_le_sum_abs _ _).trans ?_
  calc
    _ ≤ ∑ i, |p i - q i| * ((b-a)/2) := by
      refine sum_le_sum ?_
      intro i _
      rw [abs_mul]
      apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
      dsimp [m]
      exact abs_le.mpr ⟨by linarith [(h i).1],by linarith [(h i).2]⟩
    _ = _ := by rw [← sum_mul]; unfold variation; ring

theorem stable {p q x y : I → ℝ} (hp : law p) (hq : law q)
    {a b : ℝ} (h : ∀ i, a ≤ x i-y i ∧ x i-y i ≤ b)
    (margin : variation p q * (b-a) < score p x-score p y) :
    score q y < score q x := by
  have w := variation_bound (x:=fun i => x i-y i) hp hq h
  rw [pooling, pooling] at w
  linarith [(abs_le.mp w).2]

/-- Displace d mass from u to v. The drop is exactly the bound when
the two points attain the extreme contrasts. -/
def move [DecidableEq I] (p : I → ℝ) (u v : I) (d : ℝ) (i : I) :=
  p i - d*point u i + d*point v i

theorem moved_law [DecidableEq I] {p : I → ℝ} (hp : law p) (u v : I)
    {d : ℝ} (hd : 0 ≤ d) (ok : d ≤ p u) : law (move p u v d) := by
  constructor
  · intro i
    refine add_nonneg (sub_nonneg.mpr ?_) (mul_nonneg hd ((point_law v).1 i))
    by_cases h : i=u
    · simpa [point, h] using ok
    · simpa [point, h] using hp.1 i
  · unfold move
    rw [sum_add_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum, hp.2,
        (point_law u).2, (point_law v).2]
    ring

theorem moved_score [DecidableEq I] (p x : I → ℝ) (u v : I) (d : ℝ) :
    score (move p u v d) x = score p x-d*(x u-x v) := by
  unfold score move
  simp only [add_mul, sub_mul, mul_assoc, sum_add_distrib, sum_sub_distrib,
    ← mul_sum]
  change score p x - d * score (point u) x + d * score (point v) x = _
  rw [point_score,point_score]
  unfold score
  ring

theorem moved_distance [DecidableEq I] (p : I → ℝ) {u v : I}
    (hne : u ≠ v) {d : ℝ} (hd : 0 ≤ d) :
    variation p (move p u v d) = d := by
  have hx (i : I) : |p i - move p u v d i| = d * point u i + d * point v i := by
    by_cases hi : i=u
    · simp [move,point,hi,hne,abs_of_nonneg hd]
    · by_cases hj : i=v
      · simp [move,point,hj,hne.symm,abs_of_nonneg hd]
      · simp [move,point,hi,hj]
  unfold variation
  simp_rw [hx]
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, (point_law u).2, (point_law v).2]
  ring

end EquiSymbol.TurnAttention
