import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

/-! A moving address conditioned on the visible page and the emitted prefix.
H includes the state with no copy address. One matrix per observed mark.
All histories spelling that prefix use the same matrix. -/
noncomputable section
open Finset
namespace EquiSymbol.ReadingOn

variable {H Y : Type} [Fintype H]
abbrev Row (H : Type) := H → ℝ
abbrev Kernel (H : Type) := H → H → ℝ

def total (p : Row H) := ∑ i, p i

def passOn (p : Row H) (t : Kernel H) : Row H :=
  fun j => ∑ i, p i * t i j

def turn (a : Row H) (next : Kernel H) (fresh : Row H) : Kernel H :=
  fun i j => next i j + (1 - a i) * fresh j

/-- Recombine a sparse legal-successor part with a reset that does not
depend on the previous address. This includes all matched occurrences. -/
theorem filter_step (a p fresh : Row H) (next : Kernel H)
    (unit : total p = 1) (j : H) :
    passOn p (turn a next fresh) j =
      passOn p next j + (1 - ∑ i, p i * a i) * fresh j := by
  unfold total at unit
  have gap : ∑ i, p i * (1 - a i) = 1 - ∑ i, p i * a i := by
    simp only [mul_sub, mul_one, sum_sub_distrib, unit]
  unfold passOn turn
  simp only [mul_add, sum_add_distrib]
  rw [← gap, sum_mul]
  apply congrArg (_ + ·)
  exact sum_congr rfl fun _ _ => (mul_assoc _ _ _).symm

omit [Fintype H] in
theorem nonnegative_step (a fresh : Row H) (next : Kernel H)
    (ha : ∀ i, a i ≤ 1) (hf : ∀ j, 0 ≤ fresh j)
    (hn : ∀ i j, 0 ≤ next i j) (i j : H) :
    0 ≤ turn a next fresh i j :=
  add_nonneg (hn i j) (mul_nonneg (sub_nonneg.mpr (ha i)) (hf j))

/-- The lost continuation mass at a field boundary must be returned
to the reset. The sum here is over visible marks and next addresses. -/
theorem stochastic [Fintype Y] (a : Row H) (next : Y → Kernel H)
    (fresh : Y → Row H) (i : H)
    (hn : ∑ y, ∑ j, next y i j = a i)
    (hf : ∑ y, ∑ j, fresh y j = 1) :
    ∑ y, ∑ j, turn a (next y) (fresh y) i j = 1 := by
  simp only [turn, sum_add_distrib, ← mul_sum, hn, hf]
  ring

omit [Fintype H] in
theorem across_gap (a fresh : Row H) (next : Kernel H) (i : H)
    (ha : a i = 0) (hn : ∀ j, next i j = 0) :
    turn a next fresh i = fresh := by
  funext j
  simp [turn, ha, hn]

/-- Sum the masses of all finite latent histories, starting at i. -/
def paths (i : H) : List (Kernel H) → ℝ
  | [] => 1
  | k :: ks => ∑ j, k i j * paths j ks

def score (p : Row H) : List (Kernel H) → ℝ
  | [] => 1
  | k :: ks =>
    let z := passOn p k
    total z * score (fun j => z j / total z) ks

theorem refactor (p : Row H) (k : Kernel H) (ks : List (Kernel H)) :
    ∑ i, p i * paths i (k :: ks) =
    ∑ j, passOn p k j * paths j ks := by
  simp only [paths, passOn, mul_sum, sum_mul, mul_assoc]
  exact sum_comm

/-- No path selection, divisibility assumption or unique spelling is
needed, even if the target is unreachable at some step. -/
theorem marginal (ks : List (Kernel H)) (p : Row H) (unit : total p = 1)
    (hp : ∀ i, 0 ≤ p i)
    (hk : ∀ k ∈ ks, ∀ i j, 0 ≤ k i j) :
    score p ks = ∑ i, p i * paths i ks := by
  induction ks generalizing p with
  | nil => simpa [score, paths] using (show 1 = ∑ i, p i from unit.symm)
  | cons k ks ih =>
    have nn : ∀ j, 0 ≤ passOn p k j := fun j =>
      sum_nonneg fun i _ => mul_nonneg (hp i) (hk k (by simp) i j)
    have hn : 0 ≤ total (passOn p k) := sum_nonneg fun j _ => nn j
    rw [score, refactor]
    by_cases z : total (passOn p k) = 0
    · have zero : ∀ j, passOn p k j = 0 := fun j =>
        (sum_eq_zero_iff_of_nonneg (fun i _ => nn i)).mp z j (mem_univ _)
      simp only [z, zero_mul, zero, sum_const_zero]
    · have unit' : total (fun j => passOn p k j / total (passOn p k)) = 1 := by
        unfold total
        rw [← sum_div]
        exact div_self z
      rw [ih _ unit' (fun j => div_nonneg (nn j) hn)
        (fun h hs => hk h (List.mem_cons_of_mem k hs)), mul_sum]
      refine sum_congr rfl fun j _ => ?_
      field_simp

theorem single_lane (address time : ℤ) :
    address + 1 - (time + 1) = address - time := by ring

/-- Holding the prefix fixed, the pullback for an attempted continuation
subtracts a single weighted sum over *all* origins. A component for a
mismatched mark is zero in g, but it still reduces the reset budget. -/
theorem continuation_transpose (g flow fresh : Row H) :
    ∑ j, g j * (flow j - total flow * fresh j) =
    ∑ j, (g j - ∑ i, g i * fresh i) * flow j := by
  have h : ∀ j, g j * (total flow * fresh j) = total flow * (g j * fresh j) := by
    intro j
    ring
  simp only [mul_sub, h, sum_sub_distrib, sub_mul, ← mul_sum]
  rw [show total flow = ∑ j, flow j from rfl, mul_comm (∑ j, flow j)]

/-- Directional derivative identity after normalizing the posterior.
s is the observed mass. ds is the perturbation of that mass. -/
theorem normalize_transpose (p g dz : Row H) (s ds gamma : ℝ)
    (hs : s ≠ 0) (hd : ds = total dz) :
    gamma * ds / s + (∑ i, g i * ((dz i - p i * ds) / s)) =
    ∑ i, ((gamma - (∑ j, g j * p j)) + g i) / s * dz i := by
  have h : ∀ i, g i * ((dz i - p i * ds) / s) =
      (g i * dz i - (g i * p i) * ds) / s := by intro i; ring
  have k : ∀ i, (gamma - (∑ j, g j * p j) + g i) / s * dz i =
      ((gamma - (∑ j, g j * p j)) * dz i + g i * dz i) / s := by intro i; ring
  simp only [h, k, ← sum_div, sum_sub_distrib, sum_add_distrib, ← sum_mul, ← mul_sum]
  rw [show (∑ j, dz j) = ds from hd.symm]
  field_simp
  ring

/-- Exact product codes have constant pairwise squared distance. -/
def lamp (a b : H) [DecidableEq H] : ℝ := if a = b then 1 else 0

theorem equal_distance [DecidableEq H] (a b : H × H) (ne : a ≠ b) :
    ∑ p : H × H, (lamp a p - lamp b p)^2 = 2 := by
  have e : ∀ p, (lamp a p - lamp b p)^2 = lamp a p + lamp b p := by
    intro p
    by_cases u : a=p
    · subst p
      simp [lamp, Ne.symm ne]
    · by_cases v : b=p
      · subst p
        norm_num [lamp,ne]
      · simp [lamp,u,v]
  simp only [e, sum_add_distrib]
  simp [lamp]
  norm_num

/-- A positive uniform escape in the bank and a positive reset floor make
the stop action available at every visible history. -/
theorem stop_floor (a p : Row H) (epsilon floor stop : ℝ)
    (unit : total p = 1) (hp : ∀ i, 0 ≤ p i) (lo : ∀ i, a i ≤ 1 - floor)
    (positive : 0 < floor) (escape : 0 < epsilon) (draws : epsilon ≤ stop) :
    0 < floor * epsilon ∧ floor * epsilon ≤ (1 - ∑ i, p i * a i) * stop := by
  have line : ∑ i, p i * a i ≤ ∑ i, p i * (1-floor) :=
    sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (lo i) (hp i)
  unfold total at unit
  rw [← sum_mul, unit, one_mul] at line
  exact ⟨mul_pos positive escape, mul_le_mul (by linarith) draws escape.le (by linarith)⟩

/-- Two occurrences of the same displayed mark have different neighbours.
With a move probability 3/4 and fresh probabilities 1/4,1/4,1/2, dropping
their 3/5 versus 2/5 ambiguity changes the second neighbour probability. -/
theorem lost_origin :
    (3/4:ℝ) * (2/5) + (1-3/4)*(1/4) = 29/80 ∧
    (3/4:ℝ) * 0 + (1-3/4)*(1/4) = 1/16 := by norm_num

/-- A single common next-mark law is essential. Mixing the two
address-specific laws with weights 3/5 and 2/5 disagrees with a law fed
only the first address. -/
theorem hidden_feedback :
    (3/5:ℝ) * (1/8) + (2/5)*(7/8) ≠ (3/5+2/5)*(1/8) := by norm_num

end EquiSymbol.ReadingOn
