import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring

/-!
Use any square sign table satisfying the row identity of StreamCode.walsh_inner.
No power-of-two assumption enters the product construction itself. In
particular any subset of the product alphabet can be used for local pictures.
-/
namespace EquiSymbol.Factors
variable {I : Type} [Fintype I] [DecidableEq I]

def Signed {A : Type} (v : A → ℤ) := ∀ i, v i = -1 ∨ v i = 1

def Orthogonal (h : I → I → ℤ) :=
  ∀ a b : I, ∑ i, h a i * h b i = if a=b then (Fintype.card I : ℤ) else 0

def expanded (h : I → I → ℤ) (a : I × I) (p : (I × I) × Bool) : ℤ :=
  let v := h a.1 p.1.1 * h a.2 p.1.2
  if p.2 then -v else v

omit [DecidableEq I] in
theorem balance (h : I → I → ℤ) (a : I × I) : ∑ p, expanded h a p = 0 := by
  rw [Fintype.sum_prod_type]
  simp [Fintype.sum_bool,expanded]

omit [Fintype I] [DecidableEq I] in
theorem sign {h : I → I → ℤ} (hs : ∀ a, Signed (h a)) (a : I × I) :
    Signed (expanded h a) := by
  rintro ⟨⟨i,j⟩,b⟩
  rcases hs a.1 i with e|e <;> rcases hs a.2 j with f|f <;> cases b <;>
    simp [expanded,e,f]

theorem product_inner {h : I → I → ℤ} (hh : Orthogonal h) (a b : I × I) :
    ∑ p, expanded h a p * expanded h b p =
      if a=b then 2*(Fintype.card I : ℤ)^2 else 0 := by
  have pt (i j : I) :
      (∑ t, expanded h a ((i,j),t) * expanded h b ((i,j),t)) =
        2 * ((h a.1 i * h b.1 i) * (h a.2 j * h b.2 j)) := by
    rw [Fintype.sum_bool]
    simp only [expanded,Bool.false_eq_true, if_true, if_false]
    ring
  rw [Fintype.sum_prod_type]
  rw [Fintype.sum_prod_type]
  simp_rw [pt, ← Finset.mul_sum]
  rw [← Finset.sum_mul,hh,hh]
  rcases a with ⟨a,c⟩
  rcases b with ⟨b,d⟩
  by_cases x : a=b <;> by_cases y : c=d <;> simp [x,y,pow_two]

def count {A : Type} [Fintype A] (x y : A → ℤ) : ℤ :=
  ∑ i, if x i = y i then 0 else 1

theorem score {A : Type} [Fintype A] {x y : A → ℤ} (hx : Signed x) (hy : Signed y) :
    ∑ i, x i * y i = (Fintype.card A : ℤ) - 2*count x y := by
  have pt (i : A) : x i * y i = 1 - 2 * (if x i = y i then 0 else 1) := by
    rcases hx i with e|e <;> rcases hy i with f|f <;> rw [e,f] <;> decide
  simp_rw [pt]
  simp [count,Finset.sum_sub_distrib,Finset.mul_sum]

theorem distance {h : I → I → ℤ} (hs : ∀ a, Signed (h a))
    (hh : Orthogonal h) (a b : I × I) (different : a ≠ b) :
    count (expanded h a) (expanded h b) = (Fintype.card I : ℤ)^2 := by
  have id := score (sign hs a) (sign hs b)
  rw [product_inner hh, if_neg different] at id
  simp only [Fintype.card_prod, Fintype.card_bool,Nat.cast_mul,Nat.cast_ofNat] at id
  rw [pow_two]
  omega

theorem one_factor {h : I → I → ℤ} (hs : ∀ a, Signed (h a))
    (hh : Orthogonal h) {a b : I} (different : a ≠ b) :
    2 * count (h a) (h b) = (Fintype.card I : ℤ) := by
  have id := score (hs a) (hs b)
  rw [hh,if_neg different] at id
  omega

/-- The two packed factors are not a second equidistant representation. -/
theorem both_factors {h : I → I → ℤ} (hs : ∀ a, Signed (h a)) (hh : Orthogonal h)
    {a b c d : I} (first : a ≠ b) (second : c ≠ d) :
    count (h a) (h b) + count (h c) (h d) = (Fintype.card I : ℤ) := by
  have x := one_factor hs hh first
  have y := one_factor hs hh second
  omega

/-- Each factor decodes separately, so either can absorb this many flips
even if the other one has also been disturbed. -/
theorem factor_winner {h : I → I → ℤ} (hs : ∀ a, Signed (h a)) (hh : Orthogonal h)
    {x : I → ℤ} (hx : Signed x) {a : I}
    (radius : 4 * count x (h a) < (Fintype.card I : ℤ))
    (b : I) (other : a ≠ b) :
    (∑ i, x i * h b i) < (∑ i, x i * h a i) := by
  rw [score hx (hs b),score hx (hs a)]
  have gap := one_factor hs hh other
  have triangle : count (h a) (h b) ≤ count x (h a) + count x (h b) := by
    unfold count
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    split_ifs <;> omega
  omega

end EquiSymbol.Factors
