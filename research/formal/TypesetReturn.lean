import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Row selection with multiple return units. An incomplete image action
may represent several different textual strings. -/

noncomputable section
namespace EquiSymbol.TypesetReturn

structure Step where
  row : ℝ
  gate : ℝ

def photo (x : Step) := x.row * (1-x.gate)
def edit (x : Step) := x.row * x.gate

theorem row_total (x : Step) : photo x + edit x = x.row := by
  unfold photo edit
  ring

theorem valid (x : Step) (hp : 0 ≤ x.row) (h : 0 ≤ x.gate ∧ x.gate ≤ 1) :
    0 ≤ photo x ∧ 0 ≤ edit x :=
  ⟨mul_nonneg hp (sub_nonneg.mpr h.2), mul_nonneg hp h.1⟩

theorem terminal (p : ℝ) :
    photo ⟨p,0⟩ = p ∧ edit ⟨p,0⟩ = 0 := by simp [photo, edit]

variable {I : Type} [Fintype I]

theorem normalized (stop : ℝ) (steps : I → Step)
    (source : stop + ∑ i, (steps i).row = 1) :
    stop + ∑ i, (photo (steps i) + edit (steps i)) = 1 := by
  simpa only [row_total] using source

/-- A fixed sequence of observed rows. Both forms of a row induce
the same next state, so the two subtrees use the same suffix. -/
def paths : List Step → ℝ
  | [] => 1
  | x :: tail => photo x * paths tail + edit x * paths tail

def marginal : List Step → ℝ
  | [] => 1
  | x :: tail => x.row * marginal tail

theorem all_histories (xs : List Step) :
    paths xs = marginal xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [paths, ← add_mul, row_total, ih, marginal]

theorem stopped (xs : List Step) (endProb : ℝ) :
    paths xs * endProb = marginal xs * endProb := by rw [all_histories]

/-- A most probable row also minimizes the chance of returning a wrong row. -/
theorem row_risk (x y : Step) (h : y.row ≤ x.row) :
    1 - (photo x + edit x) ≤ 1 - (photo y + edit y) := by
  rw [row_total, row_total]
  linarith

theorem unit_choice (x : Step) (h : 0 < x.row) :
    photo x < edit x ↔ 1/2 < x.gate := by
  unfold photo edit
  rw [mul_lt_mul_left h]
  constructor <;> intro a <;> linarith

theorem incompatible_modes :
    ∃ x y : Step, y.row < x.row ∧ photo x < edit x ∧
      edit x < photo y ∧ x.row+y.row = 1 := by
  refine ⟨⟨52/100, 55/100⟩, ⟨48/100, 0⟩, ?_⟩
  simp only [photo,edit]
  constructor
  · linarith
  constructor
  · linarith
  constructor <;> linarith

variable {Letter Pixels : Type}

theorem no_single_reader (showInk : Letter → Pixels) (readInk : Pixels → Letter)
    (x y : Letter) (ne : x ≠ y) (same : showInk x = showInk y) :
    readInk (showInk x) ≠ x ∨ readInk (showInk y) ≠ y := by
  by_cases hx : readInk (showInk x) = x
  · exact Or.inr fun hy => ne (hx.symm.trans ((congrArg readInk same).trans hy))
  · exact Or.inl hx

theorem unique_reading (showInk : Letter → Pixels) (readInk : Pixels → Option Letter)
    (consistent : ∀ x y, readInk (showInk x) = some y → x = y)
    (x y : Letter) (hx : readInk (showInk x) = some y) :
    ∀ z, showInk z = showInk x → z = y := by
  intro z hz
  exact consistent z y (hz.symm ▸ hx)

end EquiSymbol.TypesetReturn
