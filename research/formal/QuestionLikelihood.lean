import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp

/-! Change of measure for a visual query that can jump over a run of marks.
A vertex is the number of remaining glyphs in a fixed observed question.
Edges from i to j descend strictly. The weight already includes the probability
of making the jump and its probability of writing the observed intervening ink.
Unobserved and forbidden edges have zero weight. -/
namespace EquiSymbol.QuestionLikelihood

/-- Sum over all paths, grouped by the first endpoint. -/
def Accumulates (p : ℕ → ℕ → ℝ) (f : ℕ → ℝ) : Prop :=
  f 0 = 1 ∧ ∀ i, f (i+1) = ∑ j ∈ Finset.range (i+1), p (i+1) j * f j

/-- A boundary has a unique path mass even when a surface has many spellings. -/
theorem unique (p : ℕ → ℕ → ℝ) (f g : ℕ → ℝ)
    (a : Accumulates p f) (b : Accumulates p g) (i : ℕ) : f i = g i := by
  induction i using Nat.strong_induction_on with
  | h i ih =>
    cases i with
    | zero => exact a.1.trans b.1.symm
    | succ n =>
      rw [a.2, b.2]
      exact Finset.sum_congr rfl fun j hj => congrArg _ (ih j (Finset.mem_range.mp hj))

/-- b i is the background probability of the last i marks given their prefix.
Divide each jump by the probability of its observed *whole run*. -/
noncomputable def change (p : ℕ → ℕ → ℝ) (b : ℕ → ℝ) (i j : ℕ) : ℝ := p i j * b j / b i

theorem ratio_table (p : ℕ → ℕ → ℝ) (f b : ℕ → ℝ)
    (a : Accumulates p f) (b0 : b 0 = 1) (pos : ∀ n, 0 < b n) :
    Accumulates (change p b) (fun i => f i / b i) := by
  constructor
  · dsimp only
    rw [a.1, b0, div_one]
  · intro n
    dsimp only
    rw [a.2, Finset.sum_div]
    apply Finset.sum_congr rfl
    intro j _
    unfold change
    have bj := (pos j).ne'
    have bn := (pos (n+1)).ne'
    field_simp
    ring

/-- Hence the code may sum paths of ratios without exponentiating an entire question. -/
theorem change_of_measure (p : ℕ → ℕ → ℝ) (f b z : ℕ → ℝ)
    (a : Accumulates p f) (b0 : b 0 = 1) (pos : ∀ n, 0 < b n)
    (run : Accumulates (change p b) z) (n : ℕ) : z n = f n / b n :=
  unique _ _ _ run (ratio_table p f b a b0 pos) n

/-- Conditional mass leaving a reached position sums to one. -/
theorem posterior (p : ℕ → ℕ → ℝ) (z : ℕ → ℝ)
    (a : Accumulates p z) (n : ℕ) (h : 0 < z (n+1)) :
    ∑ j ∈ Finset.range (n+1), p (n+1) j * z j / z (n+1) = 1 := by
  rw [← Finset.sum_div, ← a.2 n, div_self h.ne']

/-- Conservative majorant. Every term can overestimate its own occurrence count
or its own suffix mass. No statistical independence of overlapping jumps is needed. -/
theorem upper (p : ℕ → ℕ → ℝ) (z u : ℕ → ℝ)
    (a : Accumulates p z) (nonneg : ∀ i j, 0 ≤ p i j)
    (base : 1 ≤ u 0)
    (step : ∀ n, ∑ j ∈ Finset.range (n+1), p (n+1) j * u j ≤ u (n+1))
    (i : ℕ) : z i ≤ u i := by
  induction i using Nat.strong_induction_on with
  | h i ih =>
    cases i with
    | zero => exact a.1.le.trans base
    | succ n =>
      rw [a.2]
      exact le_trans (Finset.sum_le_sum fun j hj =>
        mul_le_mul_of_nonneg_left (ih j (Finset.mem_range.mp hj)) (nonneg _ _)) (step n)

/-- An image winner with ratio c strictly beats a challenger of image rank r. -/
theorem cannot_overtake (p : ℕ → ℕ → ℝ) (z u : ℕ → ℝ)
    (a : Accumulates p z) (nonneg : ∀ i j, 0 ≤ p i j)
    (base : 1 ≤ u 0)
    (step : ∀ n, ∑ j ∈ Finset.range (n+1), p (n+1) j * u j ≤ u (n+1))
    (i : ℕ) (r c : ℝ) (hr : 0 < r) (gap : u i < c * r^2) : z i / r^2 < c :=
  (div_lt_iff (pow_pos hr 2)).mpr (lt_of_le_of_lt (upper p z u a nonneg base step i) gap)

/-- A single-mark step and every copy of that same mark end in one state.
Their mixture is normalised across observed outcomes. -/
theorem mixture {A : Type*} (s : Finset A) (b d : A → ℝ)
    (hb : ∑ x ∈ s, b x = 1) (hd : ∑ x ∈ s, d x = 1) (w : ℝ) :
    ∑ x ∈ s, ((1 - w) * b x + w * d x) = 1 := by
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hb, hd]
  ring

/-- If a run of conditional background probability b is seen c times among
m possible starts, redistributing mass onto that run helps precisely at c/m > b. -/
theorem one_run (b c m w : ℝ) (hm : 0 < m) (hw : 0 < w) :
    b < (1-w) * b + w * (c/m) ↔ b * m < c := by
  rw [← lt_div_iff hm, show (1-w) * b + w * (c/m) = b + w * (c/m - b) by ring,
    lt_add_iff_pos_right, mul_pos_iff_of_pos_left hw, sub_pos]

end EquiSymbol.QuestionLikelihood
