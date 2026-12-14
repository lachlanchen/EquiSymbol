import Mathlib.Data.Finset.Powerset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Finset.Prod

/-!
Open signs. A unit is an identity, not a view. The score order and the membership
of the gallery have already been fixed. Only calibration membership is sampled.
All bounds are on counts, without division or independence assumptions.
-/
namespace EquiSymbol.LostSigns
open Finset
variable {ι : Type*} [DecidableEq ι] {E : Type*} [LinearOrder E]

theorem either_view (first second cut : E) :
    cut < max first second ↔ cut < first ∨ cut < second :=
  lt_max_iff

/-- A cutoff tie never creates an additional false assignment.
The top set can break score ties in any fixed order. -/
theorem prefix_obstruction (s top c wrong : Finset ι) (score : ι → E) (cut : E)
    (m k : ℕ) (size : top.card + 1 = m+k)
    (order : ∀ i ∈ top, ∀ j ∈ s \ top, score j ≤ score i)
    (rank : (c.filter (fun i => cut < score i)).card < k)
    (hold : wrong ⊆ s \ c) (strict : ∀ i ∈ wrong, cut < score i)
    (many : m ≤ wrong.card) : (c ∩ top).card < k := by
  by_contra h
  have inside : wrong ⊆ top := by
    intro j hj
    by_contra outside
    have hh : j ∈ s \ top := mem_sdiff.mpr ⟨(mem_sdiff.mp (hold hj)).1, outside⟩
    have over : c ∩ top ⊆ c.filter (fun i => cut < score i) := by
      intro i hi
      obtain ⟨hc,ht⟩ := mem_inter.mp hi
      exact mem_filter.mpr ⟨hc, lt_of_lt_of_le (strict j hj) (order i ht j hh)⟩
    exact h (lt_of_le_of_lt (card_le_card over) rank)
  have dis : Disjoint wrong (c ∩ top) := by
    refine disjoint_left.mpr ?_
    intro a ha hb
    exact (mem_sdiff.mp (hold ha)).2 (mem_inter.mp hb).1
  have sub : wrong ∪ (c ∩ top) ⊆ top := union_subset inside inter_subset_right
  have enough := card_le_card sub
  rw [card_union_of_disjoint dis] at enough
  omega

/-- Count possible calibration subsets by the number inside a fixed prefix. -/
theorem count_prefix (s top : Finset ι) (n k : ℕ) (within : top ⊆ s) :
    ((s.powersetCard n).filter (fun c => (c ∩ top).card < k)).card ≤
        ∑ j ∈ range k, top.card.choose j * (s.card - top.card).choose (n-j) := by
  let pairs := fun j => (top.powersetCard j) ×ˢ ((s \ top).powersetCard (n-j))
  let combine : Finset ι × Finset ι → Finset ι := fun p => p.2 ∪ p.1
  let families := fun j => (pairs j).image combine
  have sub : (s.powersetCard n).filter (fun c => (c ∩ top).card < k)
      ⊆ (range k).biUnion families := by
    intro c hc
    obtain ⟨inc,hk⟩ := mem_filter.mp hc
    obtain ⟨hs,hn⟩ := mem_powersetCard.mp inc
    refine mem_biUnion.mpr ⟨(c ∩ top).card, mem_range.mpr hk, ?_⟩
    refine mem_image.mpr ⟨(c ∩ top,c \ top),mem_product.mpr ⟨?_,?_⟩,sdiff_union_inter c top⟩
    · exact mem_powersetCard.mpr ⟨inter_subset_right,rfl⟩
    · refine mem_powersetCard.mpr ⟨?_,?_⟩
      · intro i hi
        obtain ⟨h1,h2⟩ := mem_sdiff.mp hi
        exact mem_sdiff.mpr ⟨hs h1,h2⟩
      · have diff := card_sdiff (show c ∩ top ⊆ c from inter_subset_left)
        rwa [sdiff_inter_self_left,hn] at diff
  refine (card_le_card sub).trans (card_biUnion_le.trans (sum_le_sum ?_))
  intro j _
  have bound : (families j).card ≤ (pairs j).card := card_image_le
  dsimp only [pairs] at bound
  rwa [card_product,card_powersetCard,card_powersetCard,card_sdiff within] at bound

/-- Given fixed scores, even a policy with further vetoes is covered by this bound. -/
theorem sampling_bound (s top : Finset ι) (score : ι → E)
    (wrong : Finset ι → Finset ι) (cut : Finset ι → E) (n m k : ℕ)
    (size : top.card + 1 = m+k) (within : top ⊆ s)
    (order : ∀ i ∈ top, ∀ j ∈ s \ top, score j ≤ score i)
    (rank : ∀ c ∈ s.powersetCard n, (c.filter (fun i => cut c < score i)).card < k)
    (hold : ∀ c ∈ s.powersetCard n, wrong c ⊆ s \ c)
    (strict : ∀ c ∈ s.powersetCard n, ∀ i ∈ wrong c, cut c < score i) :
    ((s.powersetCard n).filter (fun c => m ≤ (wrong c).card)).card ≤
        ∑ j ∈ range k, top.card.choose j * (s.card - top.card).choose (n-j) := by
  refine (card_le_card ?_).trans (count_prefix s top n k within)
  intro c hc
  obtain ⟨ok,many⟩ := mem_filter.mp hc
  exact mem_filter.mpr ⟨ok,prefix_obstruction s top c (wrong c) score (cut c)
    m k size order (rank c ok) (hold c ok) (strict c ok) many⟩

theorem simultaneous {α β : Type*} [DecidableEq β]
    (arms : Finset α) (bad : α → Finset β) (bound : α → ℕ)
    (control : ∀ a ∈ arms, (bad a).card ≤ bound a) :
    (arms.biUnion bad).card ≤ ∑ a ∈ arms, bound a :=
  card_biUnion_le.trans (sum_le_sum control)

omit [DecidableEq ι] in
theorem conditional_denominator (s : Finset ι) (n : ℕ) :
    (s.powersetCard n).card = s.card.choose n := card_powersetCard n s

/-- Contradictory required actions cannot depend only on a shared observation. -/
theorem indistinguishable {A B : Type*} (write : A → B) (x y : A) (p q : B)
    (same : x = y) (distinct : p ≠ q) : write x ≠ p ∨ write y ≠ q := by
  by_cases h : write x = p
  · right
    intro e
    exact distinct (h.symm.trans ((congrArg write same).trans e))
  · exact Or.inl h

end EquiSymbol.LostSigns
