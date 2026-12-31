import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-!
Which optical information must persist between questions? Consider one
non-gap position, any finite nonempty alphabet and a finite array of
scores. Every registered identity can be probed by a later question.
-/
noncomputable section
open Finset Real
namespace EquiSymbol.MarkSheet

variable {I : Type} [Fintype I] [Nonempty I]

def normal (z : I → ℝ) := ∑ i, exp (z i)
def p (z : I → ℝ) (i : I) := exp (z i) / normal z

theorem normal_pos (z : I → ℝ) : 0 < normal z := by
  exact sum_pos (fun i _ => exp_pos (z i)) univ_nonempty

omit [Nonempty I] in
theorem shifted (z : I → ℝ) (u : ℝ) :
    normal (fun i => z i - u) = normal z / exp u := by
  simp only [normal, exp_sub, sum_div]

/-- A query-independent denominator suffices even with a peak shift. -/
theorem read_one (z : I → ℝ) (u : ℝ) (i : I) :
    exp (z i - u) / normal (fun j => z j - u) = p z i := by
  rw [shifted, exp_sub, p]
  have h := ne_of_gt (exp_pos u)
  have hn := ne_of_gt (normal_pos z)
  field_simp

/-- Logit differences are observable when any identity can be requested. -/
theorem ratio (z : I → ℝ) (i j : I) : p z i / p z j = exp (z i - z j) := by
  have hn := ne_of_gt (normal_pos z)
  have hj := ne_of_gt (exp_pos (z j))
  unfold p
  rw [exp_sub]
  field_simp

/-- The exact equivalence classes of score vectors under all possible
    equality queries. -/
theorem all_questions (z w : I → ℝ) (a : I) :
    p z = p w ↔ ∀ i, z i - z a = w i - w a := by
  constructor
  · intro hp i
    exact exp_injective (by rw [← ratio, ← ratio, hp])
  · intro h
    funext i
    rw [← read_one z (z a) i, ← read_one w (w a) i, h i]
    have hu : (fun j => z j - z a) = (fun j => w j - w a) := funext h
    rw [hu]

/-- Necessity applies to every exact implementation, including an
    arbitrary learned compression and query decoder. -/
theorem must_separate {S : Type} (save : (I → ℝ) → S) (ask : S → I → ℝ)
    (exact_read : ∀ z, ask (save z) = p z)
    (z w : I → ℝ) (i j : I) (different : z i - z j ≠ w i - w j) :
    save z ≠ save w := by
  intro eq
  have hp : p z = p w := by rw [← exact_read, ← exact_read w, eq]
  exact different ((all_questions z w j).mp hp i)

/-- Conversely, keeping a projected key with its peak and denominator
    gives every equality feature, no weighted value vector needed. -/
theorem representation {K : Type} (score : K → I → ℝ) (key : K) (peak : ℝ)
    (D : ℝ) (ok : D = normal (fun i => score key i - peak)) :
    (fun i => exp (score key i - peak) / D) = p (score key) := by
  rw [ok]
  exact funext (read_one (score key) peak)

/-- If a later question can depend on earlier answers, equality of the
    features at each common state suffices to preserve the trace. The
    state can include the returned glyphs and the full question history. -/
theorem adaptive {S Q F : Type} (decode : S → F → S)
    (ask : S → Q) (early late : Q → F) (h : ∀ q, early q = late q)
    (fromScratch retained : ℕ → S) (initial : fromScratch 0 = retained 0)
    (step₁ : ∀ n, fromScratch (n+1) = decode (fromScratch n) (early (ask (fromScratch n))))
    (step₂ : ∀ n, retained (n+1) = decode (retained n) (late (ask (retained n)))) :
    ∀ n, fromScratch n = retained n := by
  intro n
  induction n with
  | zero => exact initial
  | succ n ih => rw [step₁, step₂, ih, h]

end EquiSymbol.MarkSheet
