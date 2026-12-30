import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
Early stopping under a distractor model with a positive probability of
supporting a second answer. All comparisons here are on exact reals.
A page's search rank starts at one. Ties go to the earlier rank.
-/

noncomputable section
namespace EquiSymbol.BoundedEvidence

def cost (rank inverseLR penalty : ℝ) := rank * (1 + penalty * inverseLR)

/-- Reverse the alternatives to remove a common letter bias. -/
theorem reverse_order (u v letter : ℝ) :
    ((u + letter) + (v - letter)) / 2 = (u + v) / 2 := by ring

/-- If an absent page sometimes contains evidence too, its likelihood
enters the denominator. Divide the likelihood ratio by the common ceiling. -/
theorem scaled (ordinary evidence rho rank : ℝ)
    (ho : 0 < ordinary) (he : 0 < evidence)
    (hp : 0 < rho) (hlt : rho < 1) (hr : 0 < rank) :
    rho * (evidence / ((1-rho)*ordinary + rho*evidence)) / rank =
      1 / cost rank (ordinary / evidence) ((1-rho)/rho) := by
  have h01 : 0 < 1-rho := sub_pos.mpr hlt
  have hden : 0 < (1-rho)*ordinary + rho*evidence := by positivity
  have hbracket : 0 < 1 + (1-rho)/rho * (ordinary / evidence) := by positivity
  unfold cost
  field_simp [hden.ne', hbracket.ne']
  ring

/-- The mixture specified in the trial has fixed odds 15. -/
theorem odds : (1 - (1:ℝ)/16)/(1/16) = 15 := by norm_num

theorem lower (a x q : ℝ) (ha : 0 ≤ a) (hx : 0 ≤ x) (hq : 0 ≤ q) :
    a ≤ cost a x q := by
  have h := mul_nonneg ha (mul_nonneg hq hx)
  unfold cost
  linarith

theorem upper (a x q : ℝ) (ha : 0 < a) (hx : 0 ≤ x) (hq : 0 ≤ q) :
    1 / cost a x q ≤ 1 / a :=
  one_div_le_one_div_of_le ha (lower a x q ha.le hx hq)

/-- Stop as soon as the current cost is at most the next unseen rank.
The weak inequality suffices since the smaller rank wins a tie. -/
theorem stop {I : Type} (a x : I → ℝ) (q cut : ℝ) (w : I)
    (ha : ∀ j, 0 < a j) (hx : ∀ j, 0 ≤ x j) (hq : 0 ≤ q)
    (done : a w < cut) (bound : cost (a w) (x w) q ≤ cut)
    (best : ∀ j, a j < cut → cost (a w) (x w) q ≤ cost (a j) (x j) q)
    (first : ∀ j, a j < a w → cost (a w) (x w) q < cost (a j) (x j) q) :
    ∀ j, cost (a w) (x w) q ≤ cost (a j) (x j) q ∧
      (cost (a w) (x w) q = cost (a j) (x j) q → a w ≤ a j) := by
  intro j
  by_cases h : a j < cut
  · refine ⟨best j h, ?_⟩
    intro eq
    exact le_of_not_gt fun h' => (first j h').ne eq
  · have hc := le_of_not_gt h
    exact ⟨bound.trans (hc.trans (lower _ _ _ (ha j).le (hx j) hq)),
      fun _ => done.le.trans hc⟩

/-- For rank one, inverse LR ≤ 1/15 is sufficient to stop. -/
theorem after_one (x : ℝ) : cost 1 x 15 ≤ 2 ↔ x ≤ 1 / 15 := by
  unfold cost
  constructor <;> intro h <;> linarith

/-- More contamination lowers the odds. -/
theorem odds_down (p r : ℝ) (hp : 0 < p) (h : p < r) :
    (1-r)/r < (1-p)/p := by
  rw [div_lt_div_iff (hp.trans h) hp]
  linarith

/-- For an earlier rank against a later one, decreasing the odds cannot
reverse an existing weak preference for the earlier rank. -/
theorem earlier_stays (a b x y q t : ℝ) (hab : a < b)
    (ht : 0 ≤ t) (htq : t < q) (wins : cost a x q ≤ cost b y q) :
    cost a x t < cost b y t := by
  have h := mul_nonneg ht (sub_nonneg.mpr wins)
  have g := mul_pos (sub_pos.mpr htq) (sub_pos.mpr hab)
  have e : q * (cost b y t - cost a x t) =
      t * (cost b y q - cost a x q) + (q-t)*(b-a) := by
    unfold cost
    ring
  have f := add_pos_of_nonneg_of_pos h g
  rw [← e] at f
  exact sub_pos.mp (pos_of_mul_pos_right f (ht.trans htq.le))

/-- A globally winning rank cannot increase as the mixture weight grows. -/
theorem winner_rank (a b x y q t : ℝ)
    (ht : 0 ≤ t) (htq : t < q)
    (old : cost a x q ≤ cost b y q) (new : cost b y t ≤ cost a x t) :
    b ≤ a := le_of_not_gt fun h =>
  (earlier_stays _ _ _ _ _ _ h ht htq old).not_le new

/-- The original unbounded comparator minimizes rank times inverse LR. -/
theorem original_limit (a b x y q : ℝ) (hq : 0 ≤ q)
    (old : a*x ≤ b*y) (new : cost b y q ≤ cost a x q) : b ≤ a := by
  have h := mul_le_mul_of_nonneg_left old hq
  unfold cost at new
  linarith

end EquiSymbol.BoundedEvidence
