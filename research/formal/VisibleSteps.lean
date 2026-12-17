import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

/-! Sufficient conditions for a static visual writer to preserve a variable-length answer.
The scores here are real numbers. Numerical error is an explicit hypothesis. -/
namespace EquiSymbol.VisibleSteps
open Finset

variable {I D H P : Type}

/-- One coordinate of one attention head. The mass can be any common
positive scaling of the exponentials of the scores. -/
noncomputable def attention (s : Finset I) (mass value : I → ℝ) : ℝ :=
  (∑ i ∈ s, mass i * value i) / ∑ i ∈ s, mass i

theorem masked_attention [DecidableEq I] (active slots : Finset I) (h : active ⊆ slots)
    (w v : I → ℝ) :
    attention slots (fun i => if i ∈ active then w i else 0) v = attention active w v := by
  have mask (f : I → ℝ) : (∑ i ∈ slots, if i ∈ active then f i else 0) = ∑ i ∈ active, f i := by
    rw [← sum_filter]
    congr 1
    ext i
    exact mem_filter.trans ⟨fun a => a.2, fun ha => ⟨h ha,ha⟩⟩
  unfold attention
  simp_rw [ite_mul, zero_mul]
  rw [mask, mask]

/-- Arbitrary contents beyond the visible prefix are harmless, including
the continuation of a different document. A new slot is written before use. -/
theorem overwritten (a b : ℕ → H) (t : ℕ) (x : H)
    (history : ∀ j < t, a j = b j) :
    ∀ j < t+1, (if j=t then x else a j) = (if j=t then x else b j) := by
  intro j hj
  by_cases h : j=t
  · simp [h]
  · simp only [if_neg h, history j (lt_of_le_of_ne (Nat.le_of_lt_succ hj) h)]

/-- Every omitted member is bounded by its root, which in turn is at
most the first unexamined root. A positive margin covers rounding at both ends. -/
theorem outside (score : D → ℝ) (root : D → ℝ) (chosen hidden : D)
    (best frontier e : ℝ)
    (member : score hidden ≤ root hidden)
    (upper : root hidden ≤ frontier + e)
    (lower : best - e ≤ score chosen) (safe : frontier + 2 * e < best) :
    score hidden < score chosen := by
  linarith

/-- Strict separation outside the short list preserves every tie inside it. -/
theorem full_modes (all tried : Finset D) (score : D → ℝ)
    (incumbent : D) (included : tried ⊆ all) (yes : incumbent ∈ tried)
    (bound : ∀ d ∈ all, d ∉ tried → score d < score incumbent) (x : D) :
    (x ∈ all ∧ ∀ d ∈ all, score d ≤ score x) ↔
    (x ∈ tried ∧ ∀ d ∈ tried, score d ≤ score x) := by
  constructor
  · rintro ⟨hx,maximum⟩
    have le := maximum incumbent (included yes)
    exact ⟨Classical.byContradiction fun n => (not_lt_of_ge le) (bound x hx n),fun d hd => maximum d (included hd)⟩
  · rintro ⟨hx,maximum⟩
    refine ⟨included hx,?_⟩
    intro d hd
    by_cases member : d ∈ tried
    · exact maximum d member
    · exact (bound d hd member).le.trans (maximum incumbent yes)

/-- None ends the reply. One action can expose a whole interval of
marks. The history type need not be a list of symbols. -/
def emit (next : H → Option (D × H)) : ℕ → H → List D
  | 0, _ => []
  | n+1, h => match next h with
    | none => []
    | some (d,k) => d :: emit next n k

/-- A relation can equate a fixed buffer to a dynamically allocated history.
It only has to hold at a committed boundary. Speculation is unrestricted. -/
theorem replay (first : H → Option (D × H)) (second : P → Option (D × P))
    (rel : H → P → Prop)
    (step : ∀ h p, rel h p →
       (first h = none ∧ second p = none) ∨
         ∃ d k l, first h = some (d,k) ∧ second p = some (d,l) ∧ rel k l)
    (cap : ℕ) (h : H) (p : P) (ok : rel h p) :
    emit first cap h = emit second cap p := by
  induction cap generalizing h p with
  | zero => rfl
  | succ n ih =>
    rcases step h p ok with ⟨a,b⟩ | ⟨d,k,l,a,b,c⟩
    · simp only [emit,a,b]
    · simp only [emit,a,b,ih k l c]

end EquiSymbol.VisibleSteps
