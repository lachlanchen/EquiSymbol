import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

/-!
Selective acquisition for glyph readers. A terminal record may contain
both unencoded pictures and a stopping event. "Exact" in the first part
means identical to a specified full model, even on a mistaken answer.
-/
namespace EquiSymbol.AdaptiveReading

open Finset

variable {X S Y N P : Type}

def sameOn (read : X → S) (full : X → Y) (s : S) : Prop :=
  ∀ x z, read x = s → read z = s → full x = full z

/-- A preview either decides an entire answer or invokes the full reader. -/
def run (read : X → S) (full : X → Y) (decide : S → Option Y) (x : X) : Y :=
  (decide (read x)).getD (full x)

theorem necessary (read : X → S) (full : X → Y) (d : S → Option Y)
    (exact : ∀ x, run read full d x = full x) {s : S}
    (h : ¬ sameOn read full s) : d s = none := by
  cases e : d s with
  | none => rfl
  | some y =>
    exfalso
    apply h
    intro x z hx hz
    have a := exact x
    have b := exact z
    simp only [run, hx, hz, e, Option.getD_some] at a b
    exact a.symm.trans b

/-- Without a resource constraint on evaluating the preview policy, the
    pointwise optimum can return immediately on precisely the constant
    observed classes. This is a bound, not an algorithm for discovering them. -/
theorem attainable (read : X → S) (full : X → Y) :
    ∃ d : S → Option Y, (∀ x, run read full d x = full x) ∧
      ∀ x, d (read x) = none ↔ ¬ sameOn read full (read x) := by
  classical
  let d : S → Option Y := fun s =>
    if h : (∃ x, read x = s) ∧ sameOn read full s then
      some (full h.left.choose)
    else none
  refine ⟨d, ?_, ?_⟩
  · intro x
    by_cases h : sameOn read full (read x)
    · have hit : (∃ a, read a = read x) ∧ sameOn read full (read x) :=
        ⟨⟨x, rfl⟩, h⟩
      simp only [run, d, dif_pos hit, Option.getD_some]
      exact h _ x hit.left.choose_spec rfl
    · simp [run, d, h]
  · intro x
    have hx : ∃ a, read a = read x := ⟨x, rfl⟩
    by_cases h : sameOn read full (read x)
    · have yes := And.intro hx h
      simp [d, yes, h, hx]
    · simp [d, h]

theorem minimum_cost (read : X → S) (full : X → Y)
    (d b : S → Option Y)
    (tight : ∀ x, b (read x) = none ↔ ¬ sameOn read full (read x))
    (exact : ∀ x, run read full d x = full x)
    (xs : Finset X) (work : X → ℝ) (h : ∀ x, 0 ≤ work x) :
    (∑ x ∈ xs, if (b (read x)).isNone then work x else 0) ≤
      ∑ x ∈ xs, if (d (read x)).isNone then work x else 0 := by
  apply sum_le_sum
  intro x _
  cases e : b (read x) with
  | none =>
    have e' := necessary read full d exact ((tight x).mp e)
    simp [e']
  | some y =>
    cases d (read x) <;> simp [h x]

/-- The image target is accepted before looking in the book. A missing
    illustration preserves the name regardless of the language vote. -/
def deliver (book : N → Option P) (paint : P → Bool → Y)
    (name : N) (direction : Bool) : N × Option Y :=
  (name, (book name).map (fun page => paint page direction))

theorem missing (book : N → Option P) (paint : P → Bool → Y)
    (n : N) (absent : book n = none) (direction : Bool) :
    deliver book paint n direction = (n, none) := by
  simp [deliver, absent]

theorem order_matters (book : N → Option P) (paint : P → Bool → Y)
    (n : N) (p : P) (hp : book n = some p)
    (h : paint p true ≠ paint p false) :
    deliver book paint n true ≠ deliver book paint n false := by
  simp [deliver, hp, h]

/-- Performance optimum with finite work costs. On each preview class,
    compare the saved expected loss to the price of a further observation.
    The price can include energy and amortised transfer at a fixed tariff. -/
def cost (early later price : S → ℝ) (more : S → Bool) (s : S) : ℝ :=
  if more s then later s + price s else early s

noncomputable def valuable (early later price : S → ℝ) (s : S) : Bool :=
  decide (price s < early s - later s)

theorem value_rule (early later price : S → ℝ) (other : S → Bool)
    (sites : Finset S) (weight : S → ℝ) (h : ∀ s, 0 ≤ weight s) :
    (∑ s ∈ sites, weight s * cost early later price (valuable early later price) s)
    ≤ ∑ s ∈ sites, weight s * cost early later price other s := by
  apply sum_le_sum
  intro s _
  apply mul_le_mul_of_nonneg_left _ (h s)
  cases otherAt : other s <;>
    by_cases v : price s < early s - later s <;>
    simp [valuable, cost, otherAt, v] <;> linarith

/-- An estimated local saving with absolute error epsilon can be used
    directly. The excess loss at any site is at most epsilon, even at ties. -/
theorem mistaken_choice (a b price estimate eps : ℝ)
    (lo : a - b - eps ≤ estimate) (hi : estimate ≤ a - b + eps) :
    (if price < estimate then b + price else a) ≤ min a (b + price) + eps := by
  rw [min_def]
  split_ifs <;> linarith

/-- The guarantee is zero outside the uncertainty band, given the same
    bound. The estimated policy then attains the lower envelope. -/
theorem outside_band (a b price estimate eps : ℝ)
    (lo : a - b - eps ≤ estimate) (hi : estimate ≤ a - b + eps)
    (margin : price + eps < a - b ∨ a - b + eps < price) :
    (if price < estimate then b + price else a) = min a (b + price) := by
  rcases margin with h | h
  · rw [if_pos (by linarith), min_eq_right (by linarith)]
  · rw [if_neg (by linarith), min_eq_left (by linarith)]

end EquiSymbol.AdaptiveReading
