import Mathlib.Order.Interval.Finset.Fin
import Mathlib.Logic.Equiv.Fintype
import Mathlib.Data.Finset.Lattice
import Mathlib.Data.Fintype.Card

/-! Exact finite coupling of the four answers, including every wrong address.
For rational laws use any common positive denominator n and repeat each outcome
on the indicated number of the n tickets. No independence hypothesis. -/
namespace EquiSymbol.Swaps

open Finset

variable {n : ℕ} {I A : Type} [DecidableEq A]

def tickets (f : Fin n → A) (a : A) : Finset (Fin n) :=
  univ.filter fun t => f t = a

def front (n k : ℕ) : Finset (Fin n) :=
  univ.filter fun t => t.val < k

theorem frontCount (k : ℕ) (h : k ≤ n) : (front n k).card = k := by
  rcases h.eq_or_lt with rfl | lt
  · have all : front k k = univ := by
      ext t
      simp [front, t.isLt]
    simp [all]
  · let z : Fin n := ⟨k,lt⟩
    have same : front n k = Iio z := by
      ext t
      simp [front,z,Fin.lt_def]
    rw [same, Fin.card_Iio]

theorem pack (s : Finset (Fin n)) :
    ∃ e : Equiv.Perm (Fin n), ∀ t : Fin n, e t ∈ s ↔ t.val < s.card := by
  have limit : s.card ≤ n := by simpa using card_le_univ s
  let t := front n s.card
  let e : { x // x ∈ t } ≃ { x // x ∈ s } := Fintype.equivOfCardEq (by
    simpa [Fintype.card_coe] using frontCount _ limit)
  refine ⟨e.extendSubtype,fun x => ?_⟩
  have h : e.extendSubtype x ∈ s ↔ x ∈ t := by
    exact ⟨fun hp => by_contra fun hn => e.extendSubtype_not_mem x hn hp,
           e.extendSubtype_mem x⟩
  simpa [t,front] using h

theorem preserve (σ : Equiv.Perm (Fin n)) (f : Fin n → A) (a : A) :
    (tickets (f ∘ σ) a).card = (tickets f a).card := by
  exact card_equiv σ (by simp [tickets])

variable [Fintype I]

def complete (f : I → Fin n → A) (gold : I → A) : Finset (Fin n) := by
  classical
  exact univ.filter fun t => ∀ i, f i t = gold i

theorem upper (f : I → Fin n → A) (gold : I → A) (i : I) :
    (complete f gold).card ≤ (tickets (f i) (gold i)).card := by
  apply card_le_card
  intro t ht
  simp [complete] at ht
  simp [tickets,ht i]

/-- Preserve every marginal, including each separate incorrect interval.
Attain the smallest success mass simultaneously. -/
theorem sharp [Nonempty I] (f : I → Fin n → A) (gold : I → A) :
    ∃ g : I → Fin n → A,
      (∀ i a, (tickets (g i) a).card = (tickets (f i) a).card) ∧
      (∃ j, (complete g gold).card = (tickets (f j) (gold j)).card ∧
           ∀ i, (complete g gold).card ≤ (tickets (f i) (gold i)).card) := by
  classical
  choose e h using fun i => pack (tickets (f i) (gold i))
  let g := fun i => f i ∘ e i
  let k := fun i => (tickets (f i) (gold i)).card
  obtain ⟨j,_,least⟩ := exists_min_image univ k univ_nonempty
  refine ⟨g,fun i a => preserve _ _ _,j,?_,fun i => ?_⟩
  · have exactPrefix : complete g gold = front n (k j) := by
      ext t
      have ok : ∀ i, g i t = gold i ↔ t.val < k i :=
        fun i => by simpa [tickets,k,g] using h i t
      simp only [complete, front,mem_filter,mem_univ,true_and]
      exact ⟨fun hall => (ok j).mp (hall j),
        fun hj i => (ok i).mpr (lt_of_lt_of_le hj (least i (mem_univ i)))⟩
    rw [exactPrefix, frontCount _ (by simpa [k] using card_le_univ (tickets (f j) (gold j)))]
  · exact (upper g gold i).trans (le_of_eq (preserve (e i) (f i) (gold i)))

theorem distinct (f : Fin n → A) {a b : A} (h : a ≠ b) :
    (tickets f a).card + (tickets f b).card ≤ n := by
  have split : Disjoint (tickets f a) (tickets f b) := by
    apply disjoint_left.mpr
    intro x ha hb
    simp [tickets] at ha hb
    exact h (ha.symm.trans hb)
  rw [← card_union_of_disjoint split]
  simpa using card_le_univ (tickets f a ∪ tickets f b)

/-- An identical law on a shared page cannot protect both distinct replies. -/
theorem blind (f : Fin n → A) {a b : A} (h : a ≠ b) :
    2*(tickets f a).card ≤ n ∨ 2*(tickets f b).card ≤ n := by
  have bound := distinct f h
  omega

theorem majority (f : Fin n → A) {a : A} (h : n < 2*(tickets f a).card) :
    ∀ b, b ≠ a → (tickets f b).card < (tickets f a).card := by
  intro b neq
  have bound := distinct f neq
  omega

theorem allModes (f : I → Fin n → A) (gold : I → A)
    (h : n < 2*(complete f gold).card) :
    ∀ i b, b ≠ gold i → (tickets (f i) b).card < (tickets (f i) (gold i)).card := by
  intro i
  have bound := upper f gold i
  exact majority (f i) (by omega)

end EquiSymbol.Swaps
