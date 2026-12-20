import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith

/-! A photograph is compared with printed exemplars. Translations of
the same heading compete for localization but not for the name margin.
The margin test below applies after an admissible set of translations
has been chosen. No claim about the recall of that first screen. -/

noncomputable section
namespace EquiSymbol.VisualAnchor

variable {P B I H : Type} [Fintype P] [Fintype B]

def inner (x y : P → ℝ) : ℝ := ∑ i, x i * y i
def IsLength (x : P → ℝ) (n : ℝ) : Prop :=
  0 ≤ n ∧ ∑ i, x i ^ 2 = n ^ 2

theorem block (x y : P → ℝ) (a b : ℝ)
    (hx : IsLength x a) (hy : IsLength y b) : inner x y ≤ a*b := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ x y
  rw [hx.2, hy.2, ← mul_pow] at h
  have hz := mul_nonneg hx.1 hy.1
  unfold inner
  nlinarith

theorem screen (x y : B → P → ℝ) (a b : B → ℝ)
    (hx : ∀ j, IsLength (x j) (a j)) (hy : ∀ j, IsLength (y j) (b j)) :
    ∑ j, inner (x j) (y j) ≤ inner a b :=
  Finset.sum_le_sum (fun j _ => block _ _ _ _ (hx j) (hy j))

theorem guarded (trueScore upper computedScore computedUpper cap error : ℝ)
    (hs : trueScore ≤ upper)
    (he : (computedScore - trueScore) + (upper - computedUpper) ≤ error)
    (h : computedUpper < cap - error) : computedScore < cap := by
  linarith

def Choose (scores : I → ℝ) (name : I → H) (keep : I → Prop)
    (floor gap : ℝ) (k : I) : Prop :=
  keep k ∧ floor ≤ scores k ∧
  (∀ i, keep i → scores i ≤ scores k) ∧
  ∀ i, keep i → name i ≠ name k → gap ≤ scores k - scores i

theorem exact (s : I → ℝ) (name : I → H) (keep : I → Prop)
    (floor gap : ℝ) (nonneg : 0 ≤ gap)
    (retained : ∀ i, floor - gap ≤ s i → keep i) (k : I) :
    Choose s name keep floor gap k ↔ Choose s name (fun _ => True) floor gap k := by
  constructor
  · rintro ⟨_,hf,hmax,hgap⟩
    refine ⟨trivial,hf,?_,?_⟩
    · intro i _
      by_cases hi : floor - gap ≤ s i
      · exact hmax i (retained i hi)
      · linarith
    · intro i _ hd
      by_cases hi : floor - gap ≤ s i
      · exact hgap i (retained i hi) hd
      · linarith
  · rintro ⟨_,hf,hmax,hgap⟩
    exact ⟨retained k (by linarith),hf,fun i _ => hmax i trivial,
      fun i _ => hgap i trivial⟩

theorem unique_name (s : I → ℝ) (name : I → H) (keep : I → Prop)
    (floor gap : ℝ) (pos : 0 < gap) (j k : I)
    (a : Choose s name keep floor gap j) (b : Choose s name keep floor gap k) :
    name k = name j := by
  by_contra hn
  linarith [a.2.2.2 k b.1 hn, b.2.2.1 j a.1]

end EquiSymbol.VisualAnchor
