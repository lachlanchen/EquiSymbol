import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

/-!
Choosing an answer by expected positional F1. All sums are finite.
The law may include the empty path, and an admissible answer must
contain at least one position. No independence of positions is assumed.
-/
noncomputable section
namespace EquiSymbol.ReadingBonds
open Finset

/-- Adjacent inclusions driven by a common uniform on the coupled branch. -/
def joint (p q r : ℝ) := (1-r)*p*q + r*min p q

theorem joint_feasible {p q r : ℝ}
    (hp : 0 < p) (hp' : p < 1) (hq : 0 < q) (hq' : q < 1)
    (hr : 0 ≤ r) (hr' : r < 1) :
    0 < joint p q r ∧ joint p q r < p ∧ joint p q r < q ∧
    0 < 1-p-q+joint p q r := by
  have ho : 0 < 1-r := by linarith
  have ha : 0 < 1-p := by linarith
  have hb : 0 < 1-q := by linarith
  have hm : 0 < min p q := lt_min hp hq
  have hmp : 0 ≤ p-min p q := sub_nonneg.mpr (min_le_left _ _)
  have hmq : 0 ≤ q-min p q := sub_nonneg.mpr (min_le_right _ _)
  have hmn : 0 ≤ 1-p-q+min p q := by
    rcases le_total p q with h|h
    · rw [min_eq_left h]; linarith
    · rw [min_eq_right h]; linarith
  unfold joint
  refine ⟨add_pos_of_pos_of_nonneg (mul_pos (mul_pos ho hp) hq)
    (mul_nonneg hr hm.le), ?_, ?_, ?_⟩
  · linarith [mul_pos (mul_pos ho hp) hb, mul_nonneg hr hmp]
  · linarith [mul_pos (mul_pos ho ha) hq, mul_nonneg hr hmq]
  · linarith [mul_pos (mul_pos ho ha) hb, mul_nonneg hr hmn]

/-- The two transition rows and the mass that arrives at a selected position. -/
theorem next_marginal {p : ℝ} (hp : 0 < p) (hp' : p < 1) (q j : ℝ) :
    (1-p-q+j)/(1-p) + (q-j)/(1-p) = 1 ∧
    (p-j)/p + j/p = 1 ∧
    (1-p)*((q-j)/(1-p)) + p*(j/p) = q := by
  have hp0 : p ≠ 0 := hp.ne'
  have ha : 1-p ≠ 0 := ne_of_gt (sub_pos.mpr hp')
  refine ⟨?_, ?_, ?_⟩ <;> field_simp

theorem coupling_excess {p q r : ℝ} (hp : 0 < p) (hp' : p < 1)
    (hq : 0 < q) (hq' : q < 1) (hr : 0 < r) : p*q < joint p q r := by
  unfold joint
  have h : 0 < min p q-p*q := by
    rcases le_total p q with h|h
    · rw [min_eq_left h]
      linarith [mul_pos hp (sub_pos.mpr hq')]
    · rw [min_eq_right h]
      linarith [mul_pos hq (sub_pos.mpr hp')]
  linarith [mul_pos hr h]

structure Step where
  jump : Bool → Bool → ℝ
  normalized : ∀ a, jump a false + jump a true = 1
  nonneg : ∀ a b, 0 ≤ jump a b

/-- Sum the conditional masses of continuations at a node. -/
def tails : List Step → Bool → ℝ
  | [], _ => 1
  | s::r, a => s.jump a false * tails r false + s.jump a true * tails r true

theorem whole_law (t : List Step) (a : Bool) : tails t a = 1 := by
  induction t generalizing a with
  | nil => rfl
  | cons h t ih => simp [tails, ih, h.normalized]

/-- Discounted sum over continuations. A true site contributes one z. -/
def suffix (z : ℝ) : List Step → Bool → ℝ
  | [], _ => 1
  | s::r, a => s.jump a false * suffix z r false + s.jump a true * z * suffix z r true

def forward (z : ℝ) (s : Step) (u v : ℝ) :=
  (u*s.jump false false + v*z*s.jump true false,
   u*s.jump false true + v*z*s.jump true true)

/-- Moving the cut one place gives exactly the same total generating
function. Forward values exclude the power at the marked site. -/
theorem move_cut (s : Step) (rest : List Step) (z u v : ℝ) :
    u*suffix z (s::rest) false + v*z*suffix z (s::rest) true =
    (forward z s u v).1*suffix z rest false +
    (forward z s u v).2*z*suffix z rest true := by
  simp only [suffix,forward]
  ring

theorem at_mark (s : Step) (rest : List Step) (z v : ℝ) :
    v*suffix z (s::rest) true =
    v*s.jump true false*suffix z rest false +
    v*s.jump true true*z*suffix z rest true := by
  simp only [suffix]
  ring

/-- Sum on the whole path by splitting at the very first transition.
Exactly one prefix node, the one reached when pre is empty, must belong.
Its score has no additional factor z. -/
def marked (z : ℝ) (rest : List Step) : List Step → Bool → ℝ
  | [], false => 0
  | [], true => suffix z rest true
  | s::pre, a => (if a then z else 1) *
    (s.jump a false * marked z rest pre false + s.jump a true * marked z rest pre true)

def through (z : ℝ) : List Step → ℝ → ℝ → ℝ × ℝ
  | [], u, v => (u,v)
  | s::pre, u, v => through z pre (forward z s u v).1 (forward z s u v).2

/-- The ordered sum of all path probabilities times 1{i selected} times
z to the number of *other* selected sites factors into the precomputed
forward and reverse passes. This covers the first and last sites too. -/
theorem prefix_times_suffix (pre rest : List Step) (z u v : ℝ) :
    u * marked z rest pre false + v * marked z rest pre true =
      (through z pre u v).2 * suffix z rest true := by
  induction pre generalizing u v with
  | nil => simp [marked,through]
  | cons s pre ih =>
    rw [through, ← ih]
    simp only [marked,forward,Bool.false_eq_true,if_false,if_true]
    ring

/-- At discount one, no correlation strength can alter the
probability of the particular marked site under the whole path law. -/
theorem suffix_one (t : List Step) (a : Bool) : suffix 1 t a = 1 := by
  induction t generalizing a with
  | nil => rfl
  | cons h t ih => simp [suffix, ih, h.normalized]

theorem site_probability (pre rest : List Step) (u v : ℝ) :
    u * marked 1 rest pre false + v * marked 1 rest pre true =
      (through 1 pre u v).2 := by
  rw [prefix_times_suffix, suffix_one, mul_one]

/-- Discrete convexity in requested length. A positive power sum admits
a chord bound even when the best set changes between the endpoints. -/
theorem earlier_slope {x : ℝ} (hx : 0 ≤ x) (hu : x ≤ 1)
    {a b : ℕ} (hab : a ≤ b) : x^a*(1-x) ≥ x^b*(1-x) := by
  exact mul_le_mul_of_nonneg_right (pow_le_pow_of_le_one hx hu hab) (by linarith)

theorem before {x : ℝ} (hx : 0 ≤ x) (hu : x ≤ 1)
    (k : ℕ) {a b : ℕ} (ha : a ≤ b) (hb : b ≤ k) :
    ((b:ℝ)-a)*(x^k*(1-x)) ≤ x^a-x^b := by
  induction b,ha using Nat.le_induction with
  | base => simp
  | succ b _ ih =>
    have h := Nat.le_of_succ_le hb
    have m := earlier_slope hx hu h
    rw [Nat.cast_succ, pow_succ]
    linarith [ih h]

theorem after {x : ℝ} (hx : 0 ≤ x) (hu : x ≤ 1)
    {k b : ℕ} (hb : k ≤ b) :
    x^k-x^b ≤ ((b:ℝ)-k)*(x^k*(1-x)) := by
  induction b,hb using Nat.le_induction with
  | base => simp
  | succ b h ih =>
    have m := earlier_slope hx hu h
    rw [Nat.cast_succ, pow_succ]
    linarith

theorem power_chord {x : ℝ} (hx : 0 ≤ x) (hu : x ≤ 1)
    {a k b : ℕ} (h : a ≤ k) (hb : k ≤ b) :
    ((b:ℝ)-a)*x^k ≤ ((b:ℝ)-k)*x^a+((k:ℝ)-a)*x^b := by
  have u : 0 ≤ (b:ℝ)-k := sub_nonneg.mpr (by exact_mod_cast hb)
  have v : 0 ≤ (k:ℝ)-a := sub_nonneg.mpr (by exact_mod_cast h)
  linarith [mul_le_mul_of_nonneg_left (before hx hu k h le_rfl) u,
    mul_le_mul_of_nonneg_left (after hx hu hb) v]

variable {I J S : Type*}

def reward (D : Finset J) (w z : J → ℝ) (k : ℕ) := ∑ j ∈ D, w j * z j ^ k

theorem score_chord (D : Finset J) (w z : J → ℝ)
    (hw : ∀ j ∈ D, 0 ≤ w j) (hz : ∀ j ∈ D, 0 ≤ z j ∧ z j ≤ 1)
    {a k b : ℕ} (ha : a ≤ k) (hb : k ≤ b) :
    ((b:ℝ)-a)*reward D w z k ≤
       ((b:ℝ)-k)*reward D w z a + ((k:ℝ)-a)*reward D w z b := by
  simp only [reward, mul_sum]
  rw [← sum_add_distrib]
  refine sum_le_sum fun j hj => ?_
  linarith [mul_le_mul_of_nonneg_left (power_chord (hz j hj).1 (hz j hj).2 ha hb) (hw j hj)]

/-- Ua and Ub must bound the best k-element values under the two sets
of endpoint weights. They need not be attained at the same addresses. -/
theorem prune (A : Finset I) (f : I → ℕ → ℝ) {a k b : ℕ}
    (ha : a ≤ k) (hb : k ≤ b)
    (ch : ∀ i ∈ A, ((b:ℝ)-a)*f i k ≤ ((b:ℝ)-k)*f i a + ((k:ℝ)-a)*f i b)
    (ua ub incumbent : ℝ) (left : ∑ i ∈ A, f i a ≤ ua)
    (right : ∑ i ∈ A, f i b ≤ ub)
    (strict : ((b:ℝ)-k)*ua + ((k:ℝ)-a)*ub < ((b:ℝ)-a)*incumbent) :
    ∑ i ∈ A, f i k < incumbent := by
  have h1 : 0 ≤ (b:ℝ)-k := sub_nonneg.mpr (by exact_mod_cast hb)
  have h2 : 0 ≤ (k:ℝ)-a := sub_nonneg.mpr (by exact_mod_cast ha)
  have h3 : 0 ≤ (b:ℝ)-a := by linarith
  have q := sum_le_sum ch
  rw [← mul_sum, sum_add_distrib, ← mul_sum, ← mul_sum] at q
  apply lt_of_not_ge
  intro contra
  linarith [mul_le_mul_of_nonneg_left left h1,mul_le_mul_of_nonneg_left right h2,
    mul_le_mul_of_nonneg_left contra h3]

/-- Weighted count specialization. With y the set of selected sites and k
the proposed length, take coeff s as P(y=s) times 2 times the number
of overlaps. A discount at the chosen mark is deliberately omitted. -/
def kernel (D : Finset J) (w z : J → ℝ) (k n : ℕ) :=
  ∑ j ∈ D, w j * z j^(n-1) * z j^k

def predicted (P : Finset S) (coeff : S → ℝ) (m : S → ℕ)
    (rule : ℕ → ℝ) := ∑ s ∈ P, coeff s * rule (m s)

theorem inclusion_discounts (D : Finset J) (P : Finset S)
    (w z : J → ℝ) (k : ℕ) (m : S → ℕ) (coeff : S → ℝ) :
    predicted P coeff m (kernel D w z k) =
    reward D (fun j => w j * ∑ s ∈ P, coeff s * z j ^ (m s-1)) z k := by
  simp only [predicted,kernel,reward,mul_sum,sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => sum_congr rfl fun s _ => ?_
  ring

/-- The rank key can be accumulated independently at every address
even for an arbitrary correlated distribution over whole responses. -/
theorem address_values (A : Finset I) (P : Finset S)
    (mass : S → ℝ) (hit : I → S → ℝ) (m : S → ℕ) (rule : ℕ → ℝ) :
    predicted P (fun s => mass s * ∑ i ∈ A, hit i s) m rule =
    ∑ i ∈ A, predicted P (fun s => mass s * hit i s) m rule := by
  simp only [predicted,mul_sum,sum_mul]
  exact sum_comm

/-- A pointwise relative error on reciprocals gives a relative
error on expected F1. Zero-length truths contribute nothing. -/
theorem relative (P : Finset S) (c : S → ℝ) (m : S → ℕ)
    (exactRule approxRule : ℕ → ℝ) (eps : ℝ) (hc : ∀ s ∈ P, 0 ≤ c s)
    (herr : ∀ s ∈ P, c s = 0 ∨
      ((1-eps)*exactRule (m s) ≤ approxRule (m s) ∧
       approxRule (m s) ≤ (1+eps)*exactRule (m s))) :
    (1-eps)*predicted P c m exactRule ≤ predicted P c m approxRule ∧
    predicted P c m approxRule ≤ (1+eps)*predicted P c m exactRule := by
  simp only [predicted,mul_sum]
  constructor
  · refine sum_le_sum fun s hs => ?_
    rcases herr s hs with e|e
    · simp [e]
    · rw [mul_left_comm]
      exact mul_le_mul_of_nonneg_left e.1 (hc s hs)
  · refine sum_le_sum fun s hs => ?_
    rcases herr s hs with e|e
    · simp [e]
    · rw [mul_left_comm _ (c s)]
      exact mul_le_mul_of_nonneg_left e.2 (hc s hs)

theorem enclosure_step {w z lo hi lo' hi' : ℝ}
    (hz : 0 ≤ z) (hlo : lo ≤ w) (hhi : w ≤ hi)
    (a : lo' ≤ lo*z) (b : hi*z ≤ hi') : lo' ≤ w*z ∧ w*z ≤ hi' := by
  exact ⟨le_trans a (mul_le_mul_of_nonneg_right hlo hz),
    le_trans (mul_le_mul_of_nonneg_right hhi hz) b⟩

/-- For a length m return the best k addresses. If another candidate
were strictly better, an omitted address would have a larger score. -/
theorem top_subset (f : I → ℝ) (A B : Finset I)
    (size : A.card = B.card)
    (rank : ∀ j ∈ B, ∀ i ∈ A, i ∉ B → f i ≤ f j) :
    ∑ i ∈ A, f i ≤ ∑ i ∈ B, f i := by
  classical
  have eq : (A \ B).card = (B \ A).card := card_sdiff_comm size
  have weighted : ((B \ A).card : ℝ) * ∑ i ∈ A \ B, f i ≤
      ((A \ B).card : ℝ) * ∑ j ∈ B \ A, f j := by
    calc
      _ = ∑ _ ∈ B \ A, ∑ i ∈ A \ B, f i := by simp
      _ ≤ ∑ j ∈ B \ A, ∑ _ ∈ A \ B, f j := by
        refine sum_le_sum fun j hj => sum_le_sum fun i hi => ?_
        exact rank j (mem_sdiff.mp hj).1 i (mem_sdiff.mp hi).1 (mem_sdiff.mp hi).2
      _ = _ := by rw [sum_comm]; simp
  rw [eq] at weighted
  have h : ∑ i ∈ A \ B, f i ≤ ∑ j ∈ B \ A, f j := by
    rcases eq_or_ne (B \ A) ∅ with h|h
    · have u : A \ B = ∅ := card_eq_zero.mp (by rw [eq,h]; simp)
      simp [u,h]
    · have m : (0:ℝ) < (B \ A).card :=
        by exact_mod_cast card_pos.mpr (nonempty_iff_ne_empty.mpr h)
      exact le_of_mul_le_mul_left weighted m
  have r := sum_inter_add_sum_diff A B f
  have t := sum_inter_add_sum_diff B A f
  rw [inter_comm] at t
  linarith

/-- A uniform error on the rule bounds utility loss after optimization.
At 62 ppm this gives at least 499969/500031 of optimal expected F1. -/
theorem chosen_fraction {opt chosen estOpt estChosen : ℝ}
    (high : estChosen ≤ (1+62/1000000)*chosen)
    (low : (1-62/1000000)*opt ≤ estOpt)
    (best : estOpt ≤ estChosen) :
    (499969/500031)*opt ≤ chosen := by linarith

end EquiSymbol.ReadingBonds
