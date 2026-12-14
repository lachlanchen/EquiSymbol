import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith

/-! First-hit correction for spatially varying impression probabilities.
The finite weights need not be normalized. The factorization of each
unforced suffix is a hypothesis, not a property of real scanner errors. -/

namespace EquiSymbol.Impression
open Finset

variable {Ω α : Type} [Fintype Ω]
noncomputable section

open scoped Classical

def mass (w : Ω → ℝ) (A : Ω → Prop) :=
  ∑ x, if A x then w x else 0

def first (A : ℕ → Ω → Prop) (j : ℕ) (x : Ω) :=
  A j x ∧ ¬ ∃ b, b < j ∧ A b x

theorem same (w : Ω → ℝ) {A B : Ω → Prop}
    (h : ∀ x, A x ↔ B x) : mass w A = mass w B := by
  unfold mass
  exact sum_congr rfl fun x _ => if_congr (h x) rfl rfl

theorem partition (w : Ω → ℝ) (A : ℕ → Ω → Prop) (D : Ω → Prop) (n : ℕ) :
    mass w (fun x => D x ∧ ∃ i, i < n ∧ A i x) =
      ∑ i ∈ range n, mass w (fun x => D x ∧ first A i x) := by
  induction n with
  | zero => simp [mass]
  | succ n ih =>
    rw [sum_range_succ, ← ih]
    unfold mass
    rw [← sum_add_distrib]
    refine sum_congr rfl ?_
    intro x _
    have more : (∃ i, i < n + 1 ∧ A i x) ↔ (∃ i, i < n ∧ A i x) ∨ A n x := by
      constructor
      · rintro ⟨i,h,f⟩
        by_cases e : i = n
        · exact Or.inr (e ▸ f)
        · exact Or.inl ⟨i, by omega, f⟩
      · rintro (⟨i,h,f⟩|f)
        · exact ⟨i,by omega,f⟩
        · exact ⟨n,by omega,f⟩
    by_cases h : ∃ i, i < n ∧ A i x <;> simp [first, more, h]

theorem appears (w : Ω → ℝ) (A : ℕ → Ω → Prop) (n : ℕ) :
    mass w (fun x => ∃ i, i < n ∧ A i x) =
      ∑ i ∈ range n, mass w (first A i) := by
  simpa using partition w A (fun _ => True) n

theorem earlier (w : Ω → ℝ) (A : ℕ → Ω → Prop) (i : ℕ) :
    mass w (first A i) = mass w (A i) -
      ∑ j ∈ range i, mass w (fun x => A i x ∧ first A j x) := by
  have r := partition w A (A i) (i+1)
  have a : (fun x => A i x ∧ ∃ b, b < i+1 ∧ A b x) = A i := by
    funext x
    exact propext ⟨And.left, fun h => ⟨h,i,by omega,h⟩⟩
  have b : (fun x => A i x ∧ first A i x) = first A i := by
    funext x
    exact propext ⟨And.right, fun h => ⟨h.1,h⟩⟩
  rw [sum_range_succ,a,b] at r
  linarith

def occurs (read : Ω → ℕ → α) (word : ℕ → α) (k i : ℕ) (x : Ω) :=
  ∀ t, t < k → read x (i+t) = word t

def agrees (word : ℕ → α) (k j i : ℕ) :=
  ∀ t, t < k → i+t < j+k → word (i+t-j) = word t

def tail (read : Ω → ℕ → α) (word : ℕ → α) (k j i : ℕ) (x : Ω) :=
  ∀ t, t < k → j+k ≤ i+t → read x (i+t) = word t

omit [Fintype Ω] in
theorem overlap (read : Ω → ℕ → α) (word : ℕ → α) (k j i : ℕ)
    (le : j ≤ i) (x : Ω) (h : occurs read word k j x) :
    occurs read word k i x ↔ agrees word k j i ∧ tail read word k j i x := by
  have early : ∀ t, i+t < j+k → read x (i+t) = word (i+t-j) := by
    intro t ht
    have r := h (i+t-j) (by omega)
    rwa [show j+(i+t-j) = i+t by omega] at r
  constructor
  · intro r
    exact ⟨fun t ht lt => (early t lt).symm.trans (r t ht),fun t ht _ => r t ht⟩
  · rintro ⟨e,l⟩ t ht
    by_cases lt : i+t < j+k
    · exact (early t lt).trans (e t ht lt)
    · exact l t ht (by omega)

omit [Fintype Ω] in
theorem no_overlap (read : Ω → ℕ → α) (word : ℕ → α) (k j i : ℕ)
    (far : j+k ≤ i) : agrees word k j i ∧
      tail read word k j i = occurs read word k i := by
  constructor
  · intro t _ h
    omega
  · funext x
    exact propext ⟨fun h t ht => h t ht (by omega), fun h t ht _ => h t ht⟩

theorem first_hit (w : Ω → ℝ) (read : Ω → ℕ → α) (word : ℕ → α)
    (k i : ℕ) (p : ℕ → ℝ)
    (factor : ∀ j < i, mass w (fun x => first (occurs read word k) j x ∧
        tail read word k j i x) = mass w (first (occurs read word k) j) * p j) :
    mass w (first (occurs read word k) i) = mass w (occurs read word k i) -
      ∑ j ∈ range i, if agrees word k j i then
        mass w (first (occurs read word k) j) * p j else 0 := by
  rw [earlier]
  congr 1
  refine sum_congr rfl ?_
  intro j hj
  have jl := mem_range.mp hj
  by_cases h : agrees word k j i
  · rw [if_pos h,← factor j jl]
    apply same
    intro x
    constructor
    · rintro ⟨t,u⟩
      exact ⟨u,((overlap read word k j i jl.le x u.1).mp t).2⟩
    · rintro ⟨u,r⟩
      exact ⟨(overlap read word k j i jl.le x u.1).mpr ⟨h,r⟩,u⟩
  · rw [if_neg h]
    unfold mass
    refine sum_eq_zero fun x _ => if_neg ?_
    rintro ⟨t,u⟩
    exact h ((overlap read word k j i jl.le x u.1).mp t).1


/-- Two independent draws exchange their tails. Only preservation of the
    joint weight is required. Positions before the cut may be dependent. -/
theorem splice (w : Ω → ℝ) (A B : Ω → Prop)
    (z : ∑ x, w x = 1) (e : Ω × Ω ≃ Ω × Ω)
    (law : ∀ t, w (e t).1 * w (e t).2 = w t.1 * w t.2)
    (a : ∀ t, A (e t).1 ↔ A t.1) (b : ∀ t, B (e t).1 ↔ B t.2) :
    mass w (fun x => A x ∧ B x) = mass w A * mass w B := by
  let F : Ω × Ω → ℝ := fun t =>
    (if A t.1 ∧ B t.1 then w t.1 else 0) * w t.2
  have lhs : ∑ t, F t = mass w (fun x => A x ∧ B x) := by
    simp only [F, Fintype.sum_prod_type, ← mul_sum, z, mul_one, mass]
    refine sum_congr rfl ?_
    intro x _
    by_cases h : A x ∧ B x <;> simp [h]
  rw [← lhs, ← Equiv.sum_comp e F, Fintype.sum_prod_type]
  unfold mass
  rw [sum_mul]
  refine sum_congr rfl ?_
  intro x _
  rw [mul_sum]
  refine sum_congr rfl ?_
  intro y _
  dsimp only [F]
  by_cases ha : A x <;> by_cases hb : B y <;> simp [a (x,y),b (x,y),ha,hb]
  exact law (x,y)

omit [Fintype Ω] in
theorem prefix_only (read : Ω → ℕ → α) (word : ℕ → α) (k j : ℕ)
    (x y : Ω) (eq : ∀ t < j+k, read x t = read y t) :
    first (occurs read word k) j x ↔ first (occurs read word k) j y := by
  have h : ∀ b, b ≤ j → (occurs read word k b x ↔ occurs read word k b y) := by
    intro b hb
    constructor
    · intro r t ht
      rw [← eq (b+t) (by omega)]
      exact r t ht
    · intro r t ht
      rw [eq (b+t) (by omega)]
      exact r t ht
  have hp : (∃ b, b < j ∧ occurs read word k b x) ↔ (∃ b, b < j ∧ occurs read word k b y) := by
    constructor
    · rintro ⟨b,hb,hx⟩
      exact ⟨b,hb,(h b hb.le).mp hx⟩
    · rintro ⟨b,hb,hy⟩
      exact ⟨b,hb,(h b hb.le).mpr hy⟩
  unfold first
  exact and_congr (h j le_rfl) (not_congr hp)

theorem factor_by_exchange (w : Ω → ℝ) (read : Ω → ℕ → α) (word : ℕ → α)
    (k j i : ℕ) (z : ∑ x, w x = 1) (e : Ω × Ω ≃ Ω × Ω)
    (law : ∀ t, w (e t).1 * w (e t).2 = w t.1 * w t.2)
    (keep : ∀ t m, m < j+k → read (e t).1 m = read t.1 m)
    (exchange : ∀ t m, j+k ≤ m → read (e t).1 m = read t.2 m) :
    mass w (fun x => first (occurs read word k) j x ∧ tail read word k j i x) =
      mass w (first (occurs read word k) j) * mass w (tail read word k j i) := by
  refine splice w _ _ z e law (fun t => prefix_only read word k j _ _ (keep t)) ?_
  intro t
  constructor
  · intro h m hm before
    rw [← exchange t (i+m) before]
    exact h m hm before
  · intro h m hm before
    rw [exchange t (i+m) before]
    exact h m hm before

omit [Fintype Ω] in
theorem product_law (s : Finset ℕ) (p : ℕ → α → ℝ) (a b : ℕ → α) (m : ℕ) :
    (∏ i ∈ s, p i (if i < m then a i else b i)) *
    (∏ i ∈ s, p i (if i < m then b i else a i)) =
      (∏ i ∈ s, p i (a i)) * (∏ i ∈ s, p i (b i)) := by
  rw [← prod_mul_distrib, ← prod_mul_distrib]
  refine prod_congr rfl ?_
  intro i _
  by_cases e : i < m <;> simp [e, mul_comm]

end
end EquiSymbol.Impression
