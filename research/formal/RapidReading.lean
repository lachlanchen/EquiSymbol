import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
Two readings of a passage. A site can include its window index. A crop may
appear in more than one window. We only need the start and end ranges
over legal sites. No independence of the perturbations is assumed.
-/
namespace EquiSymbol.RapidReading

variable {α β : Type}

/-- A choice at precision one is still the unique choice at precision two
whenever every rival's gain relative to it is smaller than the gap. -/
theorem preserve (ok : α → Prop) (a b : α → ℝ) (w : α) (g : ℝ)
    (lead : ∀ i, ok i → i ≠ w → g < a w - a i)
    (gain : ∀ i, ok i → i ≠ w → (b i - a i) - (b w - a w) ≤ g) :
    ∀ i, ok i → i ≠ w → b i < b w := by
  intro i hi h
  linarith [lead i hi h, gain i hi h]

/-- A rival need only have a different printed address. This allows tied
copies of one and the same physical answer in overlapping windows. -/
theorem preserveAddress (ok : α → Prop) (address : α → β) (a b : α → ℝ)
    (w : α) (hw : ok w) (g : ℝ)
    (lead : ∀ i, ok i → address i ≠ address w → g < a w - a i)
    (gain : ∀ i, ok i → address i ≠ address w → (b i - a i) - (b w - a w) ≤ g)
    (v : α) (hv : ok v) (best : ∀ i, ok i → b i ≤ b v) :
    address v = address w := by
  by_contra h
  linarith [best w hw, lead v hv h, gain v hv h]

/-- Four measured extrema bound all legal interval perturbations. Labels
'a' and 'b' designate the low and full precision executions. -/
theorem rangeBound (sa ea sb eb : α → ℝ) (L U R V : ℝ)
    (sites : α → Prop)
    (s : ∀ i, sites i → L ≤ sb i - sa i ∧ sb i - sa i ≤ U)
    (e : ∀ i, sites i → R ≤ eb i - ea i ∧ eb i - ea i ≤ V)
    {i j k l : α} (hi : sites i) (hj : sites j) (hk : sites k) (hl : sites l) :
    ((sb i + eb j) - (sa i + ea j)) - ((sb k + eb l) - (sa k + ea l))
        ≤ (U-L) + (V-R) := by
  linarith [(s i hi).2, (e j hj).2, (s k hk).1, (e l hl).1]

/-- If just the calibration bound is known, this theorem additionally
requires the new extrema to fit inside it. It does not assert they will. -/
theorem intervals (sa ea sb eb : α → ℝ) (L U R V limit : ℝ)
    (legal : α → α → Prop)
    (s : ∀ i j, legal i j → L ≤ sb i - sa i ∧ sb i - sa i ≤ U)
    (e : ∀ i j, legal i j → R ≤ eb j - ea j ∧ eb j - ea j ≤ V)
    (range : (U-L)+(V-R) ≤ limit)
    {i j k l : α} (win : legal k l) (other : legal i j)
    (gap : limit < (sa k + ea l) - (sa i + ea j)) :
    sb i + eb j < sb k + eb l := by
  linarith [(s i j other).2, (e i j other).2, (s k l win).1, (e k l win).1]

/-- A common offset on all left scores or all right scores disappears. -/
theorem shift (s e : α → ℝ) (L R : ℝ) (i j k l : α) :
    ((s k + L) + (e l + R)) - ((s i + L) + (e j + R))
      = (s k + e l) - (s i + e j) := by
  linarith

/-- Two crops with the same left edge. With gap equal to the width of
the error range the old winner can lose uniqueness. -/
theorem sharp (a b g : ℝ) (h : 0 < g) :
    a + b < a + (b + g) ∧
    (a + (b + g)) - (a + b) = g ∧
    (b + g - b) - (b + g - (b + g)) = g ∧
    a + (b + g) = a + (b + g + 0) := by
  constructor
  · linarith
  constructor
  · linarith
  constructor <;> linarith

end EquiSymbol.RapidReading
