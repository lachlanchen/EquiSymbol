import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Series
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
One action per visual site, together with a fixed alternative worth b.
Several actions can be correct, and none need be. We work in nats. All
sums are finite, the target need not be a probability vector, and zeros
are genuine zeros. At a positive target a forecast of zero would have
infinite loss. The support condition excludes that case explicitly.
-/

noncomputable section
open Real Finset
namespace EquiSymbol.AcceptedInk

variable {A W : Type} [Fintype A] [Fintype W]

def loss (pay q : A → ℝ) := ∑ i, -pay i * log (q i)
def cost (p x : ℝ) := x - p + p * (log p - log x)
def excess (p x : A → ℝ) := ∑ i, cost (p i) (x i)

theorem average (w : W → ℝ) (y : W → A → ℝ) (q : A → ℝ) :
    ∑ j, w j * loss (y j) q = loss (fun i => ∑ j, w j * y j i) q := by
  simp only [loss, Finset.mul_sum, Finset.sum_neg_distrib.symm,
    Finset.sum_mul]
  rw [Finset.sum_comm]
  simp only [neg_mul, mul_neg, mul_assoc, Finset.sum_neg_distrib, Finset.sum_mul]

theorem difference (p x : A → ℝ) (t : ℝ) (ht : 0 < t)
    (hp : ∑ i, p i = t) (hx : ∑ i, x i = t)
    (pn : ∀ i, 0 ≤ p i) (cover : ∀ i, 0 < p i → 0 < x i) :
    loss p (fun i => x i / t) - loss p (fun i => p i / t) = excess p x := by
  have h0 : ∑ i, (x i - p i) = 0 := by rw [sum_sub_distrib, hp, hx, sub_self]
  unfold loss excess
  rw [← sum_sub_distrib, ← zero_add (∑ i, (-p i * log (x i / t) - -p i * log (p i / t))), ← h0, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rcases (pn i).eq_or_lt with h | h
  · simp [cost, ← h]
  · rw [log_div (cover i h).ne' ht.ne', log_div h.ne' ht.ne', cost]
    ring

theorem support {p x : ℝ} (pn : 0 ≤ p) (xn : 0 ≤ x)
    (cover : 0 < p → 0 < x) (u : ℝ) :
    p * u - x * (exp u - 1) ≤ cost p x := by
  rcases pn.eq_or_lt with h | h
  · unfold cost
    rw [← h]
    nlinarith [mul_nonneg xn (exp_pos u).le]
  have a := cover h
  have b := mul_pos a (exp_pos u)
  have t := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos b h)) h.le
  rw [mul_sub, mul_div_cancel₀ _ h.ne', mul_one, log_div b.ne' h.ne',
      log_mul a.ne' (exp_pos u).ne', log_exp] at t
  unfold cost
  linarith

theorem nonneg {p x : ℝ} (pn : 0 ≤ p) (xn : 0 ≤ x) (cover : 0 < p → 0 < x) :
    0 ≤ cost p x := by simpa using support pn xn cover 0

theorem strict {p x : ℝ} (pn : 0 ≤ p) (xn : 0 ≤ x) (cover : 0 < p → 0 < x)
    (ne : x ≠ p) : 0 < cost p x := by
  rcases pn.eq_or_lt with h | h
  · rw [← h] at ne ⊢
    simpa [cost] using lt_of_le_of_ne xn ne.symm
  have a := cover h
  have t := mul_lt_mul_of_pos_left
    (log_lt_sub_one_of_pos (div_pos a h) (fun e => ne ((div_eq_one_iff_eq h.ne').mp e))) h
  rw [mul_sub, mul_div_cancel₀ _ h.ne', mul_one, log_div a.ne' h.ne'] at t
  unfold cost
  linarith

theorem unique (p x : A → ℝ) (pn : ∀ i, 0 ≤ p i) (xn : ∀ i, 0 ≤ x i)
    (cover : ∀ i, 0 < p i → 0 < x i) :
    excess p x = 0 ↔ x = p := by
  constructor
  · intro hz
    funext i
    by_contra hi
    have h := single_le_sum (f := fun j => cost (p j) (x j))
      (fun j _ => nonneg (pn j) (xn j) (cover j)) (mem_univ i)
    exact (strict (pn i) (xn i) (cover i) hi).not_le (h.trans_eq hz)
  · rintro rfl
    simp [excess, cost]


/- An exponential test tilted in opposite directions at the two actions. -/
theorem mgf (u : ℝ) :
    exp (u-u^2/2) + exp (-u-u^2/2) ≤ 2 := by
  rw [Real.exp_sub, Real.exp_sub, ← add_div]
  apply (div_le_iff₀ (exp_pos _)).mpr
  have h := Real.cosh_le_exp_half_sq u
  rw [Real.cosh_eq] at h
  linarith

theorem choice_bound {p r x y : ℝ}
    (hp : 0 ≤ p) (hr : 0 ≤ r) (hx : 0 ≤ x) (hy : 0 ≤ y)
    (cp : 0 < p → 0 < x) (cr : 0 < r → 0 < y)
    (order : x ≤ y) {u : ℝ} (hu : 0 ≤ u) :
    (p-r)*u - (p+r)*(u^2/2) ≤ cost p x + cost r y := by
  have h0 : exp (-u-u^2/2) ≤ 1 := exp_le_one_iff.mpr (by nlinarith)
  have h1 := mul_le_mul_of_nonneg_left (mgf u) hx
  have h2 := mul_nonneg (sub_nonneg.mpr order) (sub_nonneg.mpr h0)
  linarith [support hp hx cp (u-u^2/2), support hr hy cr (-u-u^2/2)]

theorem pair_regret {p r x y : ℝ}
    (hp : 0 ≤ p) (hr : 0 ≤ r) (hx : 0 ≤ x) (hy : 0 ≤ y)
    (cp : 0 < p → 0 < x) (cr : 0 < r → 0 < y)
    (actual : r ≤ p) (forecast : x ≤ y) :
    (p-r)^2 ≤ 2*(p+r)*(cost p x + cost r y) := by
  rcases (add_nonneg hp hr).eq_or_lt with h | h
  · have a : p = r := by linarith
    rw [← h,a]
    simp
  · have e := choice_bound hp hr hx hy cp cr forecast
      (div_nonneg (sub_nonneg.mpr actual) h.le)
    have id : (p-r)*((p-r)/(p+r)) - (p+r)*(((p-r)/(p+r))^2/2)
        = (p-r)^2/(2*(p+r)) := by
      field_simp
      ring
    rw [id] at e
    rw [mul_comm (2 * _)]
    exact (div_le_iff₀ (by positivity : 0 < 2 * (p+r))).mp e

theorem bounded_regret (p x : A → ℝ) (pn : ∀ i, 0 ≤ p i)
    (unit : ∀ i, p i ≤ 1) (xn : ∀ i, 0 ≤ x i)
    (cover : ∀ i, 0 < p i → 0 < x i) (a b : A)
    (actual : p b ≤ p a) (forecast : x a ≤ x b) :
    (p a - p b)^2 ≤ 4 * excess p x := by
  classical
  have plus : ∀ i, 0 ≤ cost (p i) (x i) := fun i => nonneg (pn i) (xn i) (cover i)
  by_cases h : a = b
  · rw [h, sub_self]
    have nz : 0 ≤ excess p x := sum_nonneg (fun i _ => plus i)
    nlinarith
  have z : cost (p a) (x a) + cost (p b) (x b) ≤ excess p x := by
    have m := sum_le_sum_of_subset_of_nonneg (f := fun i => cost (p i) (x i))
      (subset_univ ({a,b} : Finset A)) (fun i _ _ => plus i)
    simpa [excess, h] using m
  refine (pair_regret (pn a) (pn b) (xn a) (xn b) (cover a) (cover b)
    actual forecast).trans ?_
  exact mul_le_mul (by linarith [unit a, unit b]) z
    (add_nonneg (plus a) (plus b)) (by norm_num)


/- Equality case for a single mistaken comparison. The comparator can be
a decline or a different crop. The other coordinates stay at their truth. -/
theorem exact_charge {p r x y : ℝ}
    (hp : 0 ≤ p) (hr : 0 ≤ r) (hx : 0 ≤ x)
    (cp : 0 < p → 0 < x) (actual : r ≤ p) (forecast : x ≤ y) :
    cost p ((p+r)/2) + cost r ((p+r)/2) ≤ cost p x + cost r y := by
  rcases hp.eq_or_lt with h | h
  · have h' : r=0 := by linarith
    simp [cost, ← h, h']
    linarith
  have a := cp h
  have b := a.trans_le forecast
  have hu : 0 ≤ (p+r)/2 := by positivity
  have sign := mul_nonneg (sub_nonneg.mpr actual) (sub_nonneg.mpr (log_le_log a forecast))
  have e := nonneg hu hx (fun _ => a)
  have g := nonneg hu b.le (fun _ => b)
  unfold cost at *
  linarith

theorem attainable {p r : ℝ} (hp : 0 ≤ p) (hr : 0 ≤ r) (actual : r ≤ p) :
    ∃ x y : ℝ, 0 ≤ x ∧ x ≤ y ∧ x+y = p+r ∧ (0 < p → 0 < x) ∧
      ∀ a b, 0 ≤ a → a ≤ b → (0 < p → 0 < a) →
      cost p x + cost r y ≤ cost p a + cost r b := by
  refine ⟨(p+r)/2,(p+r)/2,by positivity, le_rfl, by ring, ?_, ?_⟩
  · intro
    positivity
  · exact fun _ _ h f c => exact_charge hp hr h c actual f

/- Reference occupancy of an ordinary multiclass forecast recovers absolute
credit. The case in which q has a zero follows by the same ratio. -/
omit [Fintype A] in
theorem reference {p q : A → ℝ} {r : A} {t : ℝ}
    (hr : 0 < p r) (fit : ∀ i, t * q i = p i) (a : A) :
    p r * (q a / q r) = p a := by
  have hpos : q r ≠ 0 := by
    intro h
    have hz := fit r
    rw [h,mul_zero] at hz
    exact hr.ne hz
  rw [← fit r, ← fit a]
  field_simp
  ring

omit [Fintype A] in
theorem binding {q : A → ℝ} {r a : A} {u : ℝ} (positive : 0 < q r)
    (h : q a = q r * exp u) (b : ℝ) :
    b * (q a / q r) = b * exp u ∧ (q r < q a ↔ 0 < u) := by
  rw [h, mul_div_cancel_left₀ _ positive.ne']
  exact ⟨rfl, (lt_mul_iff_one_lt_right positive).trans Real.one_lt_exp_iff⟩

theorem risk (p q : A → ℝ) (t : ℝ) (ht : 0 < t)
    (hp : ∑ i, p i = t) (hq : ∑ i, q i = 1)
    (unit : ∀ i, p i ≤ 1) (pn : ∀ i, 0 ≤ p i) (pos : ∀ i, 0 < q i)
    (a b : A) (best : ∀ i, p i ≤ p a) (issue : ∀ i, q i ≤ q b) :
    (p a-p b)^2 ≤ 4 * (loss p q - loss p (fun i => p i / t)) := by
  let x := fun i => t*q i
  have hx : ∑ i, x i = t := by simp only [x, ← mul_sum, hq, mul_one]
  have posx : ∀ i, 0 < x i := fun i => mul_pos ht (pos i)
  have delta := difference p x t ht hp hx pn (fun i _ => posx i)
  have norm : (fun i => x i / t) = q := by
    funext i
    exact mul_div_cancel_left₀ _ ht.ne'
  rw [norm] at delta
  rw [delta]
  exact bounded_regret p x pn unit (fun i => (posx i).le) (fun i _ => posx i)
    a b (best b) (mul_le_mul_of_nonneg_left (issue a) ht.le)


/- Two disjoint possible answer regions. For the common answer there
are 2m duplicate eligible sites and for the rare answer there is one.
Decline has payoff 1/2 for either annotation. The normalised training
target can favour a decision of arbitrarily small success probability. -/
def common (m : ℝ) := m / (m+1)
def rare (m : ℝ) := 1 / (m+1)
def frequent (m : ℝ) := common m / (2*m+1/2)
def occasional (m : ℝ) := rare m / (1+1/2)
def fallback (m : ℝ) := (frequent m + occasional m) / 2

theorem payoffs {m : ℝ} (h : 1 < m) :
    common m + rare m = 1 ∧ rare m < 1/2 ∧ 1/2 < common m := by
  have d : 0 < m+1 := by linarith
  unfold common rare
  refine ⟨?_, (div_lt_iff d).mpr ?_, (lt_div_iff d).mpr ?_⟩
  · rw [← add_div, div_self d.ne']
  · linarith
  · linarith

theorem flipped {m : ℝ} (h : 1 < m) :
    2*m*frequent m + occasional m + fallback m = 1 ∧
    frequent m < fallback m ∧ fallback m < occasional m := by
  have id : 2*m*frequent m + occasional m + fallback m = 1 := by
    unfold fallback frequent occasional common rare
    field_simp
    ring
  have inv : frequent m < occasional m := by
    unfold frequent occasional common rare
    rw [div_div, div_div]
    rw [div_lt_div_iff (by positivity) (by positivity)]
    nlinarith
  rw [fallback]
  exact ⟨id, by linarith, by linarith⟩

theorem near_one {m ε : ℝ} (h : 1 < m) (budget : 2 < (m+1)*ε) :
    1-ε < common m - rare m := by
  have d : 0 < m+1 := by linarith
  rw [common, rare, ← sub_div]
  exact (lt_div_iff d).mpr (by linarith)


def mean (w : W → ℝ) (y : W → A → ℝ) (i : A) := ∑ j, w j * y j i

omit [Fintype A] in
theorem floor (w : W → ℝ) (y : W → A → ℝ) (a : A) (v : ℝ)
    (hw : ∑ j, w j = 1) (hy : ∀ j, y j a = v) :
    mean w y a = v := by
  simp only [mean, hy, ← sum_mul, hw, one_mul]

theorem optimal (w : W → ℝ) (y : W → A → ℝ) (q : A → ℝ)
    (t : ℝ) (ht : 0 < t) (hp : ∑ i, mean w y i = t)
    (hq : ∑ i, q i = 1) (pn : ∀ i, 0 ≤ mean w y i) (qn : ∀ i, 0 ≤ q i)
    (cover : ∀ i, 0 < mean w y i → 0 < q i) :
    let bayes := fun i => mean w y i / t
    (∑ j, w j * loss (y j) bayes) ≤ ∑ j, w j * loss (y j) q ∧
    ((∑ j, w j * loss (y j) bayes) = ∑ j, w j * loss (y j) q ↔ q = bayes) := by
  let x := fun i => t*q i
  have hx : ∑ i, x i = t := by simp only [x, ← mul_sum, hq, mul_one]
  have xn : ∀ i, 0 ≤ x i := fun i => mul_nonneg ht.le (qn i)
  have posx : ∀ i, 0 < mean w y i → 0 < x i := fun i e => mul_pos ht (cover i e)
  have delta := difference (mean w y) x t ht hp hx pn posx
  have norm : (fun i => x i / t) = q := by
    funext i
    exact mul_div_cancel_left₀ _ ht.ne'
  rw [norm] at delta
  dsimp only
  rw [average, average]
  constructor
  · exact sub_nonneg.mp ((show 0 ≤ excess (mean w y) x from sum_nonneg fun i _ =>
      nonneg (pn i) (xn i) (posx i)).trans delta.ge)
  · constructor
    · intro e
      have hz : excess (mean w y) x = 0 := delta.symm.trans (sub_eq_zero.mpr e.symm)
      have h := (unique _ _ pn xn posx).mp hz
      exact norm.symm.trans (congrArg (fun f : A → ℝ => fun i => f i/t) h)
    · intro e
      rw [e]


end EquiSymbol.AcceptedInk
