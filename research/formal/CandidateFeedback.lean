import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! A sufficient test for matching a teacher's decision and a scale law
for communication between simultaneous readings. All quantities are real.
No fact about the correct answer is assumed or concluded. -/
namespace EquiSymbol.CandidateFeedback
open Finset

variable {I : Type}

def residual (s t : I → ℝ) (c : ℝ) (i : I) := s i - t i - c

def energy (A : Finset I) (s t : I → ℝ) (c : ℝ) : ℝ :=
  ∑ i ∈ A, (residual s t c i)^2

/-- The same bound holds at any common offset, in particular the
mean residual giving the least sum of squares. -/
theorem pair_error (A : Finset I) (s t : I → ℝ) (c : ℝ) (i j : I)
    (hi : i ∈ A) (hj : j ∈ A) (ne : i ≠ j) :
    ((s i - s j) - (t i - t j))^2 ≤ 2 * energy A s t c := by
  classical
  have sub : ({i,j} : Finset I) ⊆ A := by
    intro k hk
    simp only [mem_insert, mem_singleton] at hk
    rcases hk with rfl | rfl
    · exact hi
    · exact hj
  have le : ∑ k ∈ ({i,j} : Finset I), (residual s t c k)^2 ≤ energy A s t c :=
    sum_le_sum_of_subset_of_nonneg sub fun _ _ _ => sq_nonneg _
  rw [sum_insert (by simp [ne]), sum_singleton] at le
  have eq : (s i - s j) - (t i - t j) = residual s t c i - residual s t c j := by
    unfold residual
    ring
  rw [eq]
  nlinarith [sq_nonneg (residual s t c i + residual s t c j)]

theorem same_choice (A : Finset I) (s t : I → ℝ) (c gap : ℝ)
    (i : I) (hi : i ∈ A) (pos : 0 < gap)
    (leader : ∀ j ∈ A, j ≠ i → gap ≤ t i - t j)
    (small : 2 * energy A s t c < gap^2) :
    ∀ j ∈ A, j ≠ i → s j < s i := by
  intro j hj ne
  by_contra h
  have big : gap ≤ (t i - t j) - (s i - s j) := by
    linarith [leader j hj ne]
  have le := pair_error A s t c i j hi hj (Ne.symm ne)
  have h1 := mul_self_le_mul_self (le_of_lt pos) big
  nlinarith

/-- Centring is optimal, and preserves exact differences for every pair. -/
theorem centered_energy (A : Finset I) (s t : I → ℝ) (c d : ℝ)
    (mean : ∑ i ∈ A, residual s t c i = 0) :
    energy A s t d = energy A s t c + (A.card : ℝ) * (d-c)^2 := by
  have step (i : I) : residual s t d i ^2 =
      residual s t c i ^2 + (2*(c-d))*residual s t c i + (d-c)^2 := by
    unfold residual
    ring
  unfold energy
  simp_rw [step, sum_add_distrib, ← mul_sum, mean, mul_zero, add_zero, sum_const,
    nsmul_eq_mul]

theorem sharp (g : ℝ) (h : 0 < g) :
    let t := fun b : Bool => if b then g else (0 : ℝ)
    let s := fun _ : Bool => g/2
    t false < t true ∧ 2 * energy {true,false} s t 0 = g^2 ∧ s true = s false := by
  simp [energy,residual,h]
  ring

/-- One real coordinate of a head. A and B are the common numerator
and denominator. U and V are the unadjusted sums over advice markers.
The rescaling applies to the last two only. -/
noncomputable def attention (A B U V m k : ℝ) : ℝ :=
  (A + (m/(8*k))*U) / (B + (m/(8*k))*V)

theorem equal_scores (m k w : ℝ) (hm : 0 < m) (hk : 0 < k) (hw : 0 < w) :
    attention 0 (m*w) (k*w) (k*w) m k = 1/9 := by
  have ht : m / (8*k) * (k*w) = m*w/8 := by
    field_simp
    ring
  unfold attention
  rw [ht, zero_add]
  have pos : 0 < m*w + m*w/8 := by linarith [mul_pos hm hw]
  apply (div_eq_iff (ne_of_gt pos)).2
  ring

/-- Replicate all options, including the unnormalized key masses, by r. -/
theorem replicated (A B U V m k r : ℝ) (hr : 0 < r) :
    attention A B (r*U) (r*V) m (r*k) = attention A B U V m k := by
  have eq (x : ℝ) : m/(8*(r*k))*(r*x) = m/(8*k)*x := by
    by_cases h : k = 0
    · simp [h]
    field_simp
    ring
  unfold attention
  rw [eq,eq]

/-- A common query with access to markers cannot know anything
about a neighbouring choice from its marker on the very first step.
The tag is used only to route messages, never by an update function. -/
structure State (I X : Type) where
  page : X
  mark : I → X
  body : I → X

structure Layer (I X : Type) where
  common : X → (I → X) → X
  update : X → X → X → X × X

variable {X : Type}

def step (l : Layer I X) (s : State I X) : State I X :=
  ⟨l.common s.page s.mark, fun i => (l.update s.page (s.mark i) (s.body i)).1,
    fun i => (l.update s.page (s.mark i) (s.body i)).2⟩

theorem two_layer_delay (a b : Layer I X) (s t : State I X) (i : I)
    (h : s.page = t.page) (marks : s.mark = t.mark) (same : s.body i = t.body i) :
    (step b (step a s)).mark i = (step b (step a t)).mark i := by
  simp only [step,h,marks,same]

/-- A single unrestricted shared key set and identical query updates
cannot distinguish identical choice markers at any depth. -/
def broadcast (layer : X → (I → X) → X) (x : I → X) : I → X :=
  fun i => layer (x i) x

theorem common_collapse (layers : List (X → (I → X) → X)) (x : I → X) (i j : I)
    (eq : x i = x j) :
    (layers.foldl (fun z f => broadcast f z) x) i =
    (layers.foldl (fun z f => broadcast f z) x) j := by
  induction layers generalizing x with
  | nil => exact eq
  | cons l _ls ih =>
    apply ih (broadcast l x)
    simp only [broadcast, eq]

/-- The two-layer exclusion is sharp. Fix the page and both initial
markers, and change just the other body. -/
def delayLayer : Layer Bool ℕ :=
  ⟨fun _ m => m false, fun p _ v => (p + v, v)⟩

def changeOne (n : ℕ) : State Bool ℕ := ⟨0, fun _ => 0, fun i => if i then 0 else n⟩

theorem latency_sharp (n : ℕ) :
    let f := step delayLayer
    (f (f (changeOne n))).mark true = 0 ∧
    (f (f (f (changeOne n)))).mark true = n := by
  simp [step, delayLayer, changeOne]

end EquiSymbol.CandidateFeedback
