import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

/-! The origin and extent of one decision. A duration can be an index of
any finite totally ordered set. A physical gap caps the legal duration.
At training time the matching run also caps the duration. -/

noncomputable section
open Finset
namespace EquiSymbol.ReadingLength

variable {I D A B : Type} [Fintype I] [Fintype D] [LinearOrder D]

def binMass (w : I → ℝ) (run : I → D) (r : D) :=
  ∑ i, if run i = r then w i else 0

def cover (w : I → ℝ) (run : I → D) (d : D) :=
  ∑ r : D, if d ≤ r then binMass w run r else 0

/-- One suffix sum recovers every duration threshold exactly. -/
theorem recover (w : I → ℝ) (run : I → D) (d : D) :
    cover w run d = ∑ i, if d ≤ run i then w i else 0 := by
  have point (r : D) :
      (if d ≤ r then binMass w run r else 0) =
        ∑ i, if run i = r then (if d ≤ run i then w i else 0) else 0 := by
    unfold binMass
    by_cases h : d ≤ r
    · rw [if_pos h]
      apply sum_congr rfl
      intro i _
      by_cases hi : run i = r <;> simp [hi, h]
    · rw [if_neg h]
      symm
      apply sum_eq_zero
      intro i _
      by_cases hi : run i = r <;> simp [hi, h]
  unfold cover
  simp_rw [point]
  rw [sum_comm]
  simp

def budget (w : I → ℝ) (b : D → ℝ) (room : I → D) :=
  ∑ i, w i * ∑ d, if d ≤ room i then b d else 0

/-- One row per permissible duration or one column per source site
gives the same partition function. -/
theorem exchange (w : I → ℝ) (b : D → ℝ) (room : I → D) :
    ∑ d, cover w room d * b d = budget w b room := by
  unfold budget
  simp_rw [recover, sum_mul, mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  apply sum_congr rfl
  intro d _
  by_cases h : d ≤ room i <;> simp [h]

theorem normalized (w : I → ℝ) (b : D → ℝ) (room : I → D)
    (positive : 0 < budget w b room) :
    ∑ d, cover w room d * b d / budget w b room = 1 := by
  rw [← sum_div, exchange, div_self positive.ne']

theorem matching_mass (w : I → ℝ) (b : D → ℝ) (room run : I → D)
    (legal : ∀ i, run i ≤ room i) (d : D) :
    cover w run d * b d / budget w b room =
      ∑ i, if d ≤ room i ∧ d ≤ run i then w i * b d / budget w b room else 0 := by
  rw [recover, sum_mul, sum_div]
  apply sum_congr rfl
  intro i _
  by_cases hi : d ≤ run i
  · simp [hi, le_trans hi (legal i)]
  · simp [hi]

/-- An acyclic path can use a given edge only once. Split each such
path immediately before and after the edge. Every other path is unchanged. -/
def through [Fintype A] [Fintype B] (pre : A → ℝ) (post : B → ℝ) (edge : ℝ) :=
  ∑ a, ∑ b, pre a * edge * post b

theorem split [Fintype A] [Fintype B] (pre : A → ℝ) (post : B → ℝ) (edge : ℝ) :
    through pre post edge = (∑ a, pre a) * edge * (∑ b, post b) := by
  unfold through
  simp_rw [← mul_sum, ← sum_mul]

theorem reweight [Fintype A] [Fintype B] (pre : A → ℝ) (post : B → ℝ)
    (edge other factor : ℝ) (h : other + through pre post edge ≠ 0) :
    (other + through pre post (factor * edge)) / (other + through pre post edge) =
    1 + (factor - 1) * ((∑ a, pre a) * edge * (∑ b, post b) /
      (other + through pre post edge)) := by
  simp only [split] at h ⊢
  field_simp
  ring

/-! Ω is the finite set of all paths out to a fixed horizon, allowing a
stopped path to remain stopped. Remaining follow-up randomness can be
arbitrary. Pending paths with a known emitted prefix form a subset of Ω. -/
variable {Ω Y : Type} [DecidableEq Y]

def weight (p : Ω → ℝ) (s : Finset Ω) := ∑ i ∈ s, p i

def joint (p : Ω → ℝ) (s : Finset Ω) (next : Ω → Y) (y : Y) :=
  ∑ i ∈ s, if next i = y then p i else 0

theorem support (p : Ω → ℝ) (s f : Finset Ω) (next : Ω → Y) (y : Y)
    (hp : ∀ i, 0 ≤ p i) (sub : f ⊆ s) (same : ∀ i ∈ f, next i = y) :
    weight p f ≤ joint p s next y := by
  unfold weight joint
  calc
    _ = ∑ i ∈ f, if next i = y then p i else 0 :=
      sum_congr rfl fun i h => (if_pos (same i h)).symm
    _ ≤ _ := sum_le_sum_of_subset_of_nonneg sub (by
      intro i _ _
      exact ite_nonneg (hp i) le_rfl)

theorem rival (p : Ω → ℝ) (s : Finset Ω) (next : Ω → Y) (y z : Y)
    (hp : ∀ i, 0 ≤ p i) (diff : z ≠ y) :
    joint p s next y + joint p s next z ≤ weight p s := by
  unfold joint weight
  rw [← sum_add_distrib]
  apply sum_le_sum
  intro i _
  by_cases e : next i = y
  · simp [e, Ne.symm diff]
  · by_cases u : next i = z <;> simp [e, u, hp i, diff]

/-- A set of pending segments can force several greedy outputs, even
though the location of the text remains uncertain. At every depth j, s j
contains all paths agreeing through the previous decision. The disjoint
mass of paths that have already diverged can be subtracted from one. -/
theorem advance [Fintype Ω] {k : ℕ} (p : Ω → ℝ) (s : Fin k → Finset Ω)
    (path : Ω → Fin k → Y) (f : Finset Ω) (word : Fin k → Y)
    (hp : ∀ i, 0 ≤ p i) (unit : ∑ i, p i = 1)
    (active : ∀ j, f ⊆ s j) (agree : ∀ i ∈ f, path i = word)
    (majority : 1 < 2 * weight p f) :
    ∀ j z, z ≠ word j →
    joint p (s j) (fun i => path i j) z / weight p (s j) <
      joint p (s j) (fun i => path i j) (word j) / weight p (s j) := by
  intro j z diff
  have bound : weight p (s j) ≤ 1 := by
    rw [← unit]
    exact sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun i _ _ => hp i)
  have enough : weight p f ≤ weight p (s j) :=
    sum_le_sum_of_subset_of_nonneg (active j) (fun i _ _ => hp i)
  have pos : 0 < weight p (s j) := by linarith
  have a := support p (s j) f (fun i => path i j) (word j) hp (active j)
    (fun i hi => congrFun (agree i hi) j)
  have b := rival p (s j) (fun i => path i j) (word j) z hp diff
  apply (div_lt_div_right pos).mpr
  linarith

theorem tie_threshold : (1/2:ℝ) + (1/2) = 1 ∧ ¬ ((1/2:ℝ) < 1/2) := by norm_num

theorem visible_reversal :
    (7/20:ℝ) > 3/10 ∧ (3/10:ℝ) + 3/10 > 7/20 ∧
    (3/10:ℝ) + 3/10 + 7/20 + 1/20 = 1 := by norm_num

end EquiSymbol.ReadingLength
