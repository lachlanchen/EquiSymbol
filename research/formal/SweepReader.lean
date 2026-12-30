import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Reading a collection of sheets

A quotation keeps its provenance. A reply from the image bank has a
different route at every sheet but just one address in the answer space.
The real-valued factors below are after exponentiation, before a response
normalizer. The scores on each page need not sum to one.
-/
namespace EquiSymbol.SweepReader
open Finset
noncomputable section

variable {J I W : Type*} [Fintype J]

/-- A normalized background and nonempty maximal matches. Restrict I to
active starts, so no empty run ever requires a vote. -/
def prior [Fintype I] (bg : J → ℝ) (width : I → ℝ)
    (votes : I → J → ℝ) (j : J) :=
  (bg j + ∑ i, width i ^ 2 * votes i j) / (1 + ∑ i, width i ^ 2)

theorem count_vote (hits : J → ℝ) (pos : 0 < ∑ j, hits j) :
    (∑ j, hits j / (∑ k, hits k)) = 1 := by
  rw [← Finset.sum_div, div_self pos.ne']

theorem prior_normalized [Fintype I] (bg : J → ℝ) (width : I → ℝ)
    (votes : I → J → ℝ) (hb : ∑ j, bg j = 1) (hv : ∀ i, ∑ j, votes i j = 1) :
    ∑ j, prior bg width votes j = 1 := by
  have h : 0 < 1 + ∑ i, width i ^ 2 :=
    add_pos_of_pos_of_nonneg zero_lt_one (sum_nonneg fun i _ => sq_nonneg _)
  unfold prior
  rw [← Finset.sum_div, sum_add_distrib, hb, sum_comm]
  simp_rw [← mul_sum, hv, mul_one]
  exact div_self h.ne'

omit [Fintype J] in
theorem every_page [Fintype I] {bg : J → ℝ} (width : I → ℝ)
    {votes : I → J → ℝ} (hb : ∀ j, 0 < bg j)
    (hv : ∀ i j, 0 ≤ votes i j) (j : J) : 0 < prior bg width votes j := by
  apply div_pos
  · exact add_pos_of_pos_of_nonneg (hb j)
      (sum_nonneg fun i _ => mul_nonneg (sq_nonneg _) (hv i j))
  · exact add_pos_of_pos_of_nonneg zero_lt_one (sum_nonneg fun i _ => sq_nonneg _)

variable {X : J → Type*}

/-- An interval has an address on one page only. All routes to a bank
image share the same physical output address. -/
def raw (p : J → ℝ) (u : ∀ j, X j → ℝ) (v : J → W → ℝ) :
    (Sigma X ⊕ W) → ℝ
  | .inl ⟨j,x⟩ => p j * u j x
  | .inr w => ∑ j, p j * v j w

def reduced (p : J → ℝ) (m : J → ℝ) (v : J → W → ℝ) : (J ⊕ W) → ℝ
  | .inl j => p j * m j
  | .inr w => ∑ j, p j * v j w

def restore (top : ∀ j, X j) : (J ⊕ W) → (Sigma X ⊕ W)
  | .inl j => .inl ⟨j,top j⟩
  | .inr w => .inr w

def forget : (Sigma X ⊕ W) → (J ⊕ W)
  | .inl ⟨j,_⟩ => .inl j
  | .inr w => .inr w

theorem picked (p : J → ℝ) (u : ∀ j, X j → ℝ) (v : J → W → ℝ)
    (top : ∀ j, X j) (y : J ⊕ W) :
    raw p u v (restore top y) = reduced p (fun j => u j (top j)) v y := by
  cases y <;> rfl

theorem dropped {p : J → ℝ} {u : ∀ j, X j → ℝ} (v : J → W → ℝ)
    {top : ∀ j, X j} (hp : ∀ j, 0 ≤ p j) (hw : ∀ j x, u j x ≤ u j (top j))
    (y : Sigma X ⊕ W) :
    raw p u v y ≤ reduced p (fun j => u j (top j)) v (forget y) := by
  rcases y with ⟨j,x⟩ | w
  · exact mul_le_mul_of_nonneg_left (hw j x) (hp j)
  · exact le_rfl

/-- The reduced decision is an exact mode of the full action space.
Conversely, a selected local maximum cannot be a global winner unless
its summary wins. -/
theorem decision {p : J → ℝ} {u : ∀ j, X j → ℝ} (v : J → W → ℝ)
    {top : ∀ j, X j} (hp : ∀ j, 0 ≤ p j) (hw : ∀ j x, u j x ≤ u j (top j))
    (a : J ⊕ W) :
    (∀ b, reduced p (fun j => u j (top j)) v b ≤ reduced p (fun j => u j (top j)) v a)
    ↔ (∀ y, raw p u v y ≤ raw p u v (restore top a)) := by
  constructor
  · intro h y
    rw [picked]
    exact (dropped v hp hw y).trans (h (forget y))
  · intro h b
    simpa only [picked] using h (restore top b)

/-- For stable ties, use any order that places the chosen sheet peak
before other equal peaks on that sheet. The policy decides the order of
sheets and bank entries. -/
theorem stable {p : J → ℝ} {u : ∀ j, X j → ℝ} (v : J → W → ℝ)
    {top : ∀ j, X j} (hp : ∀ j, 0 ≤ p j) (hw : ∀ j x, u j x ≤ u j (top j))
    (rank : (Sigma X ⊕ W) → ℕ) (a : J ⊕ W)
    (best : ∀ b, reduced p (fun j => u j (top j)) v b ≤
       reduced p (fun j => u j (top j)) v a)
    (inside : ∀ y, raw p u v (restore top (forget y)) = raw p u v y →
       rank (restore top (forget y)) ≤ rank y)
    (outside : ∀ b, reduced p (fun j => u j (top j)) v b =
       reduced p (fun j => u j (top j)) v a →
       rank (restore top a) ≤ rank (restore top b))
    (y : Sigma X ⊕ W) (tie : raw p u v y = raw p u v (restore top a)) :
    rank (restore top a) ≤ rank y := by
  have h := dropped v hp hw y
  rw [tie, picked] at h
  have he := (best (forget y)).antisymm h
  exact (outside (forget y) he).trans (inside y (by rw [tie, picked, picked, he]))

/-- A single scalar per sheet replaces the complete list of interval
masses in the normalizer. -/
theorem denominator [∀ j, Fintype (X j)] [Fintype W]
    (p : J → ℝ) (u : ∀ j, X j → ℝ) (v : J → W → ℝ) :
    (∑ j, p j * ((∑ x, u j x) + ∑ w, v j w)) =
    (∑ j, ∑ x, raw p u v (.inl ⟨j,x⟩)) + ∑ w, raw p u v (.inr w) := by
  simp only [raw, mul_add, sum_add_distrib, mul_sum]
  exact congrArg (_ + ·) sum_comm

/-- Length priors at two scales cancel the page boundary exactly. -/
theorem flatten {mass allMarks : ℝ} (m : ℝ) (positive : 0 < mass) :
    mass / allMarks * (m / mass) = m / allMarks := by
  rw [div_mul_div_comm, mul_comm allMarks, mul_div_mul_left m allMarks positive.ne']

/-- Shortlisting is safe for the full decision if every rival's possible
gain and omitted quotation are both below the incumbent. A shared omitted
tail can be used, or a tighter bound per learned image. -/
theorem certify {A : Type*} (score seen cap : A → ℝ) (a : A)
    (lower : seen a ≤ score a) (upper : ∀ x, score x ≤ seen x + cap x)
    (margin : ∀ x, x ≠ a → seen x + cap x < seen a) :
    ∀ x, x ≠ a → score x < score a := by
  intro x ne
  exact lt_of_le_of_lt (upper x) (lt_of_lt_of_le (margin x ne) lower)

theorem tail_bound [DecidableEq J] (p localScore bound : J → ℝ) (chosen : Finset J)
    (hn : ∀ j, 0 ≤ p j) (hb : ∀ j, j ∉ chosen → localScore j ≤ bound j) :
    ∑ j, p j * localScore j ≤ (∑ j ∈ chosen, p j * localScore j) +
        ∑ j ∈ chosenᶜ, p j * bound j := by
  classical
  rw [← sum_add_sum_compl chosen (fun j => p j * localScore j)]
  exact add_le_add le_rfl (sum_le_sum fun j hj =>
    mul_le_mul_of_nonneg_left (hb j (mem_compl.mp hj)) (hn j))

/-- An interval beats both individual bank routes but loses to their sum.
Local normalizers can also reverse the ordering of two quoted locations. -/
theorem counterexamples :
    ((3:ℝ) > 2 ∧ 3 < (2:ℝ) + 2) ∧
    ((4:ℝ) > 3 ∧ (4:ℝ)/(4+4) < 3/(3+1)) := by norm_num

end
end EquiSymbol.SweepReader
