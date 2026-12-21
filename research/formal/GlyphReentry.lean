import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

/-!
A coarse reader retains a statistic of the page and question. The writer
can see more of both. This analysis conditions on a single value of the
retained statistic. The cue can be the whole reply as glyphs.

T is the hidden answer region. An action may cover many possible regions.
W g t is the joint mass of glyph stream g and target t within this cell.
There is no requirement that the two cues be independent.
-/

noncomputable section
namespace EquiSymbol.GlyphReentry
open Finset

variable {G T A : Type} [Fintype G] [Fintype T]

def utility (w : G → T → ℝ) (u : A → T → ℝ) (g : G) (a : A) :=
  ∑ t, w g t * u a t

def score (v : G → A → ℝ) (p : G → A) := ∑ g, v g (p g)

def optimal (v : G → A → ℝ) (p : G → A) := ∀ g a, v g a ≤ v g (p g)

def fixedBest (v : G → A → ℝ) (a : A) :=
  ∀ b, score v (fun _ => b) ≤ score v (fun _ => a)

variable {v h : G → A → ℝ} {p r : G → A} {a : A}

/-- The correct loss for delayed choice is utility forgone on the changed
decision, even if the hidden word itself is never named. -/
theorem accounting (v : G → A → ℝ) (p r : G → A) :
    score v p - score v r = ∑ g, (v g (p g) - v g (r g)) := by
  simp only [score, sum_sub_distrib]

theorem gain (hp : optimal v p) (r : G → A) :
    score v r ≤ score v p := by
  exact sum_le_sum fun g _ => hp g (r g)

theorem strict_iff (hp : optimal v p) :
    score v (fun _ => a) < score v p ↔ ∃ g b, v g a < v g b := by
  constructor
  · intro lt
    by_contra bad
    have same : optimal v (fun _ => a) := by
      intro g b
      exact le_of_not_gt fun h => bad ⟨g, b, h⟩
    exact (not_le.mpr lt) (gain same p)
  · rintro ⟨g, b, gt⟩
    exact sum_lt_sum (fun x _ => hp x a)
      ⟨g, mem_univ _, lt_of_lt_of_le gt (hp g b)⟩

theorem common_iff (hp : optimal v p) :
    score v (fun _ => a) = score v p ↔ ∀ g b, v g b ≤ v g a := by
  constructor
  · intro e g b
    exact le_of_not_gt fun x =>
      (ne_of_lt ((strict_iff hp).mpr ⟨g, b, x⟩)) e
  · intro hb
    exact le_antisymm (gain hp _) (gain (show optimal v (fun _ => a) from hb) p)

/-- A deterministic rendering of an already retained statistic is constant
within its cell. It cannot improve the optimum even by one decision. -/
theorem no_hidden_signal (hp : optimal v p) (ha : fixedBest v a)
    (g₀ : G) (single : ∀ g, g ≠ g₀ → ∀ b, v g b = 0) :
    score v (fun _ => a) = score v p := by
  have eq : score v p = score v (fun _ => p g₀) := by
    apply sum_congr rfl
    intro g _
    by_cases e : g = g₀
    · rw [e]
    · rw [single _ e, single _ e]
  exact le_antisymm (gain hp _) (eq.symm ▸ ha (p g₀))

theorem proportional (hp : optimal v p) (a : A) (w : G → ℝ) (b : A → ℝ)
    (hw : ∀ g, 0 ≤ w g) (best : ∀ y, b y ≤ b a)
    (fac : ∀ g y, v g y = w g * b y) :
    score v (fun _ => a) = score v p := by
  refine (common_iff hp).mpr ?_
  intro g y
  rw [fac, fac]
  exact mul_le_mul_of_nonneg_left (best y) (hw g)

omit [Fintype G] in
theorem independent (w : G → T → ℝ) (u : A → T → ℝ)
    (x : G → ℝ) (y : T → ℝ) (hw : ∀ g t, w g t = x g * y t)
    (g : G) (a : A) :
    utility w u g a = x g * ∑ t, y t * u a t := by
  simp only [utility, hw, mul_sum, mul_assoc]

/-- Only contrast error matters. An arbitrary cue-specific energy offset
cancels. The two compared cuts may overlap. -/
theorem regret_bound (hr : optimal h r) (p : G → A) (ε : G → ℝ)
    (close : ∀ g i j, (v g i - v g j) - (h g i - h g j) ≤ ε g) :
    score v p - score v r ≤ ∑ g, ε g := by
  rw [accounting]
  apply sum_le_sum
  intro g _
  linarith [hr g (p g), close g (p g) (r g)]

theorem net_gain (hr : optimal h r) (p : G → A) (ε : G → ℝ)
    (close : ∀ g i j, (v g i - v g j) - (h g i - h g j) ≤ ε g)
    (margin : (∑ g, ε g) < score v p - score v (fun _ => a)) :
    score v (fun _ => a) < score v r := by
  linarith [regret_bound hr p ε close]

omit [Fintype G] in
theorem shared_offset (k : G → ℝ) (v : G → A → ℝ) (g : G) (i j : A) :
    (v g i + k g) - (v g j + k g) = v g i - v g j := by ring

omit [Fintype G] in
/-- Compare two crops with utilities in [0,1]. A posterior error on
an area where these crops receive the same credit does not contribute. -/
theorem support (w z : G → T → ℝ) (u : A → T → ℝ)
    (g : G) (i j : A) :
    (utility w u g i - utility w u g j) - (utility z u g i - utility z u g j) =
      ∑ t, (w g t - z g t) * (u i t - u j t) := by
  simp only [utility, ← sum_sub_distrib]
  apply sum_congr rfl
  intro t _
  ring

omit [Fintype G] in
theorem contrast_error (w z : G → T → ℝ) (u : A → T → ℝ)
    (g : G) (i j : A) :
    (utility w u g i - utility w u g j) - (utility z u g i - utility z u g j) ≤
      ∑ t, |w g t - z g t| * |u i t - u j t| := by
  rw [support]
  apply sum_le_sum
  intro t _
  rw [← abs_mul]
  exact le_abs_self _

namespace Equilibrium

variable {I : Type} [Fintype I]

def weighted (b e : I → ℝ) := ∑ i, b i * e i

def bound (b e : I → ℝ) (i : I) := b i * e i / weighted b e

theorem normalized (b e : I → ℝ) (pos : 0 < weighted b e) :
    ∑ i, bound b e i = 1 := by
  unfold bound
  rw [← sum_div]
  exact div_self pos.ne'

theorem equilibrium (b e : I → ℝ) (free : ℝ) (mass : I → ℝ)
    (law : ∀ i, mass i = free * (b i * e i))
    (conserve : free + ∑ i, mass i = 1) :
    free * (1 + weighted b e) = 1 := by
  simp only [law, ← mul_sum] at conserve
  simpa only [weighted, mul_add, mul_one] using conserve

theorem condition (b e : I → ℝ) (free : ℝ) (mass : I → ℝ)
    (law : ∀ i, mass i = free * (b i * e i)) (hf : 0 < free) (i : I) :
    mass i / (∑ j, mass j) = bound b e i := by
  simp only [law, ← mul_sum]
  exact mul_div_mul_left _ _ hf.ne'

/-- The improvement for a fixed utility is determined by enrichment among
the acceptable targets. This calculation imposes no calibration assumption. -/
theorem enrichment (b e u : I → ℝ) (pos : 0 < weighted b e) :
    (∑ i, bound b e i * u i) - weighted b u =
      (∑ i, b i * (e i - weighted b e) * u i) / weighted b e := by
  apply (eq_div_iff pos.ne').mpr
  rw [sub_mul, sum_mul, show weighted b u = ∑ i, b i * u i from rfl, sum_mul, ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  unfold bound
  have ne := pos.ne'
  field_simp
  ring

theorem neutral (b : I → ℝ) (mass : ∑ i, b i = 1) (k : ℝ) (pos : 0 < k) (i : I) :
    bound b (fun _ => k) i = b i := by
  simp only [bound, weighted, ← sum_mul, mass, one_mul, mul_div_cancel_right₀ _ pos.ne']

end Equilibrium
end EquiSymbol.GlyphReentry
