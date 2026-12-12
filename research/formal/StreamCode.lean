import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators

/-!
Addresses and columns index the same Boolean cube. The two physical bits
for a column are opposite, represented below by integers −1 and +1.
A different ordering of columns has no effect on these sums.
-/

namespace EquiSymbol.StreamCode
open scoped BigOperators
variable {ι : Type} [Fintype ι] [DecidableEq ι]

abbrev Word (ι : Type) := ι → Bool
abbrev Place (ι : Type) := Word ι × Bool

def entry (x y : Bool) : ℤ := if x && y then -1 else 1

def walsh (a k : Word ι) : ℤ := ∏ i : ι, entry (a i) (k i)

/-- The bitwise parity character. The first and second wires have opposite signs. -/
def code (a : Word ι) (p : Place ι) : ℤ :=
  if p.2 then walsh a p.1 else -walsh a p.1

def mismatch (a b : ℤ) : ℤ := if a = b then 0 else 1

def errors {α : Type} [Fintype α] (x y : α → ℤ) : ℤ := ∑ p, mismatch (x p) (y p)

def signs {α : Type} (x : α → ℤ) : Prop := ∀ p, x p = -1 ∨ x p = 1

theorem signed_walsh (a k : Word ι) : walsh a k = -1 ∨ walsh a k = 1 := by
  unfold walsh
  generalize (Finset.univ : Finset ι) = s
  induction s using Finset.induction_on with
  | empty => simp
  | @insert i s hn ih =>
    rw [Finset.prod_insert hn]
    rcases ih with h | h <;> rw [h] <;> unfold entry <;> split <;> decide

theorem signed_code (a : Word ι) : signs (code a) := by
  rintro ⟨k,b⟩
  have h := signed_walsh a k
  cases b <;> simp only [code, Bool.false_eq_true, if_false, if_true] <;> omega

theorem zero_mean (a : Word ι) : ∑ p, code a p = 0 := by
  rw [Fintype.sum_prod_type]
  simp [Fintype.sum_bool, code]

theorem walsh_inner (a b : Word ι) :
    ∑ k, walsh a k * walsh b k =
    if a = b then (2:ℤ) ^ Fintype.card ι else 0 := by
  have h : ∀ k : Word ι, walsh a k * walsh b k =
      ∏ i : ι, entry (a i) (k i) * entry (b i) (k i) := by
    intro k
    unfold walsh
    exact (Finset.prod_mul_distrib).symm
  simp_rw [h]
  rw [← Fintype.prod_sum (κ := fun _ : ι => Bool)
          (fun i j => entry (a i) j * entry (b i) j)]
  have f (x y : Bool) : ∑ j : Bool, entry x j * entry y j =
      if x = y then (2 : ℤ) else 0 := by
    cases x <;> cases y <;> rw [Fintype.sum_bool] <;> decide
  simp_rw [f]
  by_cases same : a = b
  · subst b
    simp
  · rw [if_neg same]
    obtain ⟨i,hi⟩ : ∃ i, a i ≠ b i := by
      by_contra hn
      exact same (funext fun i => by
        by_contra hne
        exact hn ⟨i,hne⟩)
    exact Finset.prod_eq_zero (Finset.mem_univ i) (if_neg hi)

theorem orthogonal (a b : Word ι) :
    ∑ p, code a p * code b p =
      if a = b then 2 * (2 : ℤ) ^ Fintype.card ι else 0 := by
  rw [Fintype.sum_prod_type]
  simp only [Fintype.sum_bool, code, Bool.false_eq_true, if_false, if_true, neg_mul_neg, ← two_mul]
  rw [← Finset.mul_sum, walsh_inner]
  split <;> simp

/-- Recover each coefficient of an arbitrary integer superposition without a learned head. -/
theorem recover (m : Word ι → ℤ) (a : Word ι) :
    ∑ p, (∑ b, m b * code b p) * code a p =
      m a * (2 * (2 : ℤ)^Fintype.card ι) := by
  simp only [Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm]
  simp_rw [← Finset.mul_sum, orthogonal]
  simp [mul_ite]

theorem correlation {α : Type} [Fintype α] {x y : α → ℤ}
    (hx : signs x) (hy : signs y) :
    ∑ p, x p * y p = (Fintype.card α:ℤ) - 2 * errors x y := by
  have term (p : α) : x p * y p = 1 - 2*mismatch (x p) (y p) := by
    rcases hx p with h | h <;> rcases hy p with g | g <;> rw [h,g] <;> decide
  simp_rw [term]
  simp [Finset.sum_sub_distrib, errors, Finset.mul_sum]

theorem equidistant (a b : Word ι) (h : a ≠ b) :
    errors (code a) (code b) = (2:ℤ) ^ Fintype.card ι := by
  have t := correlation (signed_code a) (signed_code b)
  rw [orthogonal, if_neg h] at t
  simp only [Place, Word, Fintype.card_prod, Fintype.card_fun, Fintype.card_bool,
       Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat] at t
  omega

theorem error_triangle {α : Type} [Fintype α] (x y z : α → ℤ) :
    errors x z ≤ errors x y + errors y z := by
  unfold errors
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum ?_
  intro p _
  unfold mismatch
  split_ifs <;> omega

/-- Exact decision rule for the physical channel. Every competing address is included. -/
theorem correctable (a : Word ι) (x : Place ι → ℤ) (hx : signs x)
    (ok : 2 * errors x (code a) < (2:ℤ) ^ Fintype.card ι)
    (b : Word ι) (hd : a ≠ b) :
    (∑ p, x p * code b p) < (∑ p, x p * code a p) := by
  rw [correlation hx (signed_code a), correlation hx (signed_code b)]
  have t := error_triangle (code a) x (code b)
  rw [equidistant _ _ hd] at t
  have h : errors (code a) x = errors x (code a) := by
    simp [errors,mismatch,eq_comm]
  omega

/-- The strict bound is sharp. Replace the second wire in every pair by the rival's. -/
theorem midpoint (a b : Word ι) (hd : a ≠ b) :
    ∃ x : Place ι → ℤ, signs x ∧
      2*errors x (code a) = (2:ℤ) ^ Fintype.card ι ∧
      2*errors x (code b) = (2:ℤ) ^ Fintype.card ι := by
  let x := fun p : Place ι => if p.2 then code b p else code a p
  refine ⟨x, fun p => ?_, ?_, ?_⟩
  · dsimp [x]
    split
    · exact signed_code b p
    · exact signed_code a p
  all_goals
    rw [← equidistant a b hd]
    unfold errors
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type, Finset.mul_sum]
    refine Finset.sum_congr rfl ?_
    intro k _
    rw [Fintype.sum_bool,Fintype.sum_bool]
    simp only [x,code,Bool.false_eq_true, if_false, if_true]
    rcases signed_walsh a k with ha | ha <;> rcases signed_walsh b k with hb | hb <;>
      rw [ha,hb] <;> decide

theorem radius_14 (a : Word (Fin 14)) (x : Place (Fin 14) → ℤ)
    (hx : signs x) (ok : errors x (code a) ≤ 8191) (b : Word (Fin 14)) (hd : a ≠ b) :
    (∑ p, x p * code b p) < (∑ p, x p * code a p) := by
  apply correctable a x hx _ b hd
  rw [Fintype.card_fin]
  omega

end EquiSymbol.StreamCode

namespace EquiSymbol.StreamCode
open scoped BigOperators
variable {ι : Type} [Fintype ι] [DecidableEq ι]

/-- A processed coordinate contributes its signed kernel. An unprocessed one
    enforces exact matching between the input and output address. -/
def atBit (s : Finset ι) (k j : Word ι) (i : ι) : ℤ :=
  if i ∈ s then entry (k i) (j i) else if k i = j i then 1 else 0

def partialSum (s : Finset ι) (f : Word ι → ℤ) (k : Word ι) : ℤ :=
  ∑ j, f j * ∏ t, atBit s k j t

def butterfly (i : ι) (f : Word ι → ℤ) (k : Word ι) : ℤ :=
  f (Function.update k i false) + entry (k i) true * f (Function.update k i true)

def transform (l : List ι) (f : Word ι → ℤ) : Word ι → ℤ := l.foldr butterfly f

theorem initial (f : Word ι → ℤ) : partialSum ∅ f = f := by
  funext k
  unfold partialSum
  rw [Finset.sum_eq_single k]
  · simp [atBit]
  · intro j _ hj
    obtain ⟨i,hi⟩ : ∃ i, k i ≠ j i := by
      by_contra hn
      exact hj (funext fun i => by
        by_contra hne
        exact hn ⟨i,Ne.symm hne⟩)
    have z : atBit ∅ k j i = 0 := by simp [atBit,hi]
    rw [Finset.prod_eq_zero (Finset.mem_univ i) z, mul_zero]
  · simp

theorem step (f : Word ι → ℤ) (s : Finset ι) (i : ι) (hi : i ∉ s) :
    butterfly i (partialSum s f) = partialSum (insert i s) f := by
  funext k
  unfold butterfly partialSum
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_
  intro j _
  have factor (u : Finset ι) (a : Word ι) :
      (∏ t, atBit u a j t) =
      atBit u a j i * ∏ t ∈ Finset.univ.erase i, atBit u a j t :=
    (Finset.mul_prod_erase _ _ (Finset.mem_univ i)).symm
  have untouched (b : Bool) :
      (∏ t ∈ Finset.univ.erase i, atBit s (Function.update k i b) j t) =
      ∏ t ∈ Finset.univ.erase i, atBit (insert i s) k j t := by
    refine Finset.prod_congr rfl ?_
    intro t ht
    have hne := (Finset.mem_erase.mp ht).1
    simp [atBit,hne,Function.update]
  rw [factor s _,factor s _,factor (insert i s) k, untouched,untouched]
  cases v : j i <;> simp [atBit,hi,v,entry]

theorem transform_eq (l : List ι) (f : Word ι → ℤ) (distinct : l.Nodup) :
    transform l f = partialSum l.toFinset f := by
  induction l with
  | nil => simpa [transform] using (initial f).symm
  | cons i tail ih =>
    obtain ⟨hi,ht⟩ := List.nodup_cons.mp distinct
    have hf : i ∉ tail.toFinset := by simpa
    change butterfly i (transform tail f) = _
    rw [ih ht,step _ _ _ hf]
    simp

/-- The sum-and-difference program on every pair equals the correlation
    against every complete physical word for *any* received signal. -/
theorem exact_decoder (x : Place ι → ℤ) (l : List ι)
    (distinct : l.Nodup) (all : l.toFinset = Finset.univ) (a : Word ι) :
    transform l (fun k => x (k,true)-x (k,false)) a = ∑ p, x p * code a p := by
  rw [transform_eq _ _ distinct,all,Fintype.sum_prod_type]
  unfold partialSum
  refine Finset.sum_congr rfl ?_
  intro k _
  rw [Fintype.sum_bool]
  simp [atBit,code,walsh,add_mul,sub_eq_add_neg]

end EquiSymbol.StreamCode
