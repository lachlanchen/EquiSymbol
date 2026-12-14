import Mathlib.Data.Finset.Lattice
import Mathlib.Data.Finset.Card

/-!
A deterministic rank inequality for a second look at the original resolution.
No distributional assumptions occur here. With a uniformly random held index
the fraction of rejected indices is the conditional chance of rejection.
-/
namespace EquiSymbol.Crossing
open Finset

variable {ι : Type*} [DecidableEq ι]

def high (S : Finset ι) (x : ι → ℕ) (k : ℕ) :=
  S.filter fun i => k ≤ (S.filter fun j => x j < x i).card

theorem upper_rank (S : Finset ι) (x : ι → ℕ) (k : ℕ) (hk : k ≤ S.card) :
    (high S x k).card + k ≤ S.card := by
  by_cases h : (high S x k).Nonempty
  · obtain ⟨a, ha, hmin⟩ := exists_min_image (high S x k) x h
    let L := S.filter fun j => x j < x a
    have hl : k ≤ L.card := (mem_filter.mp ha).2
    have hd : Disjoint (high S x k) L := by
      apply disjoint_left.mpr
      intro j hj hjl
      exact (not_lt_of_ge (hmin j hj)) (mem_filter.mp hjl).2
    have hu : high S x k ∪ L ⊆ S := union_subset (filter_subset _ _) (filter_subset _ _)
    have hb := card_le_card hu
    rw [card_union_of_disjoint hd] at hb
    exact le_trans (Nat.add_le_add_left hl _) hb
  · rw [not_nonempty_iff_eq_empty.mp h, card_empty, zero_add]
    exact hk

def dropped (S : Finset ι) (x c : ι → ℕ) (keep : ι → Bool) :=
  S.filter fun i => keep i = true ∧ c i < x i

theorem secondary_bound (S : Finset ι) (x c : ι → ℕ) (keep : ι → Bool) (k : ℕ)
    (hk : k ≤ S.card)
    (hcal : ∀ i ∈ S, k ≤ ((S.erase i).filter fun j => x j ≤ c i).card) :
    (dropped S x c keep).card + k ≤ S.card := by
  have hs : dropped S x c keep ⊆ high S x k := by
    intro i hi
    obtain ⟨hm, _, hl⟩ := mem_filter.mp hi
    apply mem_filter.mpr
    refine ⟨hm, (hcal i hm).trans (card_le_card ?_)⟩
    intro j hj
    obtain ⟨hj',h⟩ := mem_filter.mp hj
    exact mem_filter.mpr ⟨(mem_erase.mp hj').2, lt_of_le_of_lt h hl⟩
  exact (Nat.add_le_add_right (card_le_card hs) k).trans (upper_rank S x k hk)

def rank (n : ℕ) := min n ((199*(n+1) + 199)/200)

theorem coverage (S : Finset ι) (x c : ι → ℕ) (keep : ι → Bool) (n : ℕ)
    (hc : S.card = n + 1)
    (hcal : ∀ i ∈ S, rank n ≤ ((S.erase i).filter fun j => x j ≤ c i).card) :
    200 * (dropped S x c keep).card ≤ max 200 (n + 1) := by
  have hk : rank n ≤ S.card := by rw [hc]; unfold rank; omega
  have v := secondary_bound S x c keep _ hk hcal
  rw [hc] at v
  unfold rank at v
  omega

omit [DecidableEq ι] in
theorem pooled_limit (S : Finset ι) (x : ι → ℕ) (a b : ℕ) (h : a ≤ b) :
    (S.filter fun i => x i ≤ a).card ≤ (S.filter fun i => x i ≤ b).card := by
  apply card_le_card
  intro i hi
  obtain ⟨hm,hx⟩ := mem_filter.mp hi
  exact mem_filter.mpr ⟨hm, hx.trans h⟩

def transitions : List Bool → ℕ
  | a :: b :: t => (if a = b then 0 else 1) + transitions (b :: t)
  | _ => 0

def halfSum (a b c d : Bool) : ℕ :=
  a.toNat + b.toNat + c.toNat + d.toNat

theorem equal_average_different_edges :
    halfSum false false true true = halfSum false true false true ∧
    transitions [false,false,true,true] = 1 ∧
    transitions [false,true,false,true] = 3 := by decide

end EquiSymbol.Crossing
