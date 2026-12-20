import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination

/-!
The speech act is read from a question image.  Only the relative scores
of ordinary writing, quoting original marks and interleaving them matter.
Here a and b are the reciprocal square roots of six and two.  The signs
of the axes have no effect on the projection.  All claims use real numbers.
-/

noncomputable section
namespace EquiSymbol.AlphabetChoice

def u (a x y z : ℝ) := a * (2*x - y - z)
def v (b y z : ℝ) := b * (y - z)
def write (a s : ℝ) := 2*a*s
def quoteMark (a b s t : ℝ) := -a*s + b*t
def compose (a b s t : ℝ) := -a*s - b*t
def avg (x y z : ℝ) := (x+y+z)/3

variable {a b : ℝ}
variable (ha : 6*a*a = 1) (hb : 2*b*b = 1)

theorem sum_zero (a b s t : ℝ) :
    write a s + quoteMark a b s t + compose a b s t = 0 := by
  unfold write quoteMark compose
  ring

include ha in
theorem centred_first (x y z : ℝ) :
    write a (u a x y z) = x - avg x y z := by
  unfold write u avg
  linear_combination (2*x - y - z)/3 * ha

include ha hb in
theorem centred_second (x y z : ℝ) :
    quoteMark a b (u a x y z) (v b y z) = y - avg x y z := by
  unfold quoteMark u v avg
  linear_combination (y + z - 2*x)/6 * ha + (y-z)/2 * hb

include ha hb in
theorem centred_third (x y z : ℝ) :
    compose a b (u a x y z) (v b y z) = z - avg x y z := by
  unfold compose u v avg
  linear_combination (y + z - 2*x)/6 * ha + (z-y)/2 * hb

/- Including ties.  The reverse comparisons and all score margins are retained. -/
include ha hb in
theorem margins (x y z : ℝ) :
    let s := u a x y z
    let t := v b y z
    write a s - quoteMark a b s t = x-y ∧
    write a s - compose a b s t = x-z ∧
    quoteMark a b s t - compose a b s t = y-z := by
  dsimp only
  rw [centred_first ha, centred_second ha hb, centred_third ha hb]
  constructor
  · ring
  constructor <;> ring

/- The slope penalty of a two-coordinate head is exactly that of its
reconstructed, centred head. -/
include ha hb in
theorem slope (s t : ℝ) :
    (write a s)^2 + (quoteMark a b s t)^2 + (compose a b s t)^2 = s^2+t^2 := by
  unfold write quoteMark compose
  linear_combination s^2 * ha + t^2 * hb

/- At any row, regardless of x, y and z, the squared loss separates into
two projected coordinates and a nonnegative penalty on the common score.
For a target with unit sum choose the unpenalized common bias 1/3. -/
include ha hb in
theorem row_loss (x y z s t c : ℝ) :
    (write a s + c - x)^2 + (quoteMark a b s t + c - y)^2 +
        (compose a b s t + c - z)^2 =
    (s-u a x y z)^2 + (t-v b y z)^2 + 3*(c-avg x y z)^2 := by
  unfold write quoteMark compose u v avg
  linear_combination (s^2 - (2*x-y-z)^2/6)*ha + (t^2 - (y-z)^2/2)*hb

/-- Encode a dense slope or bias only once, not once per prediction. -/
theorem affine (a b x y z X Y Z h : ℝ) :
    u a (x+h*X) (y+h*Y) (z+h*Z) = u a x y z + h*u a X Y Z ∧
    v b (y+h*Y) (z+h*Z) = v b y z + h*v b Y Z := by
  unfold u v
  constructor <;> ring

/-- A scalar with two affine readouts cannot preserve all margins
(x-z,y-z) even on three one-hot actions.  This is a lower bound on
linear contrast coordinates, not on the number of separating regions. -/
theorem one_coordinate_impossible (p q r A B C D : ℝ)
    (p₁ : A*p+B = 1) (q₁ : A*q+B = 0) (r₁ : A*r+B = -1)
    (p₂ : C*p+D = 0) (q₂ : C*q+D = 1) (r₂ : C*r+D = -1) : False := by
  have hp : (A*p+B-(A*r+B))*(C*q+D-(C*r+D)) =
      (A*q+B-(A*r+B))*(C*p+D-(C*r+D)) := by ring
  rw [p₁,r₁,q₂,r₂,q₁,p₂] at hp
  linarith only [hp]

/-- Finite precision is a separate obligation.  Twice the largest
absolute error is a sufficient margin for every strict comparison. -/
theorem stable (x y x' y' e : ℝ) (left : x-e ≤ x') (right : y' ≤ y+e)
    (margin : 2*e < x-y) : y' < x' := by
  linarith

end EquiSymbol.AlphabetChoice
