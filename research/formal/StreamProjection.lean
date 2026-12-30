import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Lattice

/-!
An exact description of the endpoints still useful to a pointer reader.

At a fixed start, adding a mark unions a set of page coordinates with the existing
set. The marks can occur in any order, intersect one another or contain no writing.
A recall cut alone cannot support binary search for precision. Instead sweep over
a short range of *integer* false positive budgets and intersect two monotone cuts.
-/

namespace EquiSymbol.StreamProjection
open Finset

def accept (n t f : ℕ) : Prop := 4 * n ≤ 5 * t ∧ 4 * (t + f) ≤ 5 * t

def required (n : ℕ) := (4 * n + 4) / 5

def budget (n b : ℕ) : Prop := required n / 4 ≤ b ∧ b ≤ n / 4

def floorHits (n b : ℕ) := max (required n) (4 * b)

theorem budget_window (n : ℕ) :
    required n / 4 ≤ n / 4 ∧ n / 4 ≤ required n / 4 + (n+19)/20 := by
  unfold required
  omega

theorem decompose (n t f : ℕ) (h : t ≤ n) :
    accept n t f ↔ ∃ b, budget n b ∧ floorHits n b ≤ t ∧ f ≤ b := by
  unfold accept budget floorHits required
  constructor
  · intro good
    exact ⟨t / 4, by omega⟩
  · rintro ⟨b, hb, ht, hf⟩
    omega

def low (D : Finset ℕ) (t : ℕ → ℕ) (n b : ℕ) :=
  D.filter fun i => floorHits n b ≤ t i

def high (D : Finset ℕ) (f : ℕ → ℕ) (b : ℕ) :=
  D.filter fun i => f i ≤ b

def band (D : Finset ℕ) (t f : ℕ → ℕ) (n b i : ℕ) : Prop :=
  ∃ (u : (low D t n b).Nonempty) (v : (high D f b).Nonempty),
    (low D t n b).min' u ≤ i ∧ i ≤ (high D f b).max' v

variable {D : Finset ℕ} {t f : ℕ → ℕ} {i n : ℕ}

theorem band_exact (hi : i ∈ D) (ht : Monotone t) (hf : Monotone f) (b : ℕ) :
    band D t f n b i ↔ floorHits n b ≤ t i ∧ f i ≤ b := by
  constructor
  · rintro ⟨u, v, h, k⟩
    have a := (mem_filter.mp ((low D t n b).min'_mem u)).2
    have z := (mem_filter.mp ((high D f b).max'_mem v)).2
    exact ⟨a.trans (ht h), (hf k).trans z⟩
  · rintro ⟨h, k⟩
    have a : i ∈ low D t n b := mem_filter.mpr ⟨hi, h⟩
    have z : i ∈ high D f b := mem_filter.mpr ⟨hi, k⟩
    exact ⟨⟨i,a⟩, ⟨i,z⟩, min'_le _ _ a, le_max' _ _ z⟩

theorem search (hi : i ∈ D) (ht : Monotone t) (hf : Monotone f) (hs : t i ≤ n) :
    accept n (t i) (f i) ↔ ∃ b, budget n b ∧ band D t f n b i := by
  simp only [band_exact hi ht hf, decompose _ _ _ hs]

variable {A : Type} [DecidableEq A]

def hits (G : Finset A) (P : ℕ → Finset A) (j : ℕ) := (P j ∩ G).card

def misses (G : Finset A) (P : ℕ → Finset A) (j : ℕ) := (P j \ G).card

theorem monotone_counts (G : Finset A) {P : ℕ → Finset A} (grow : Monotone P) :
    Monotone (hits G P) ∧ Monotone (misses G P) := by
  constructor
  · intro j k hj
    apply card_le_card
    intro a ha
    obtain ⟨h₁,h₂⟩ := mem_inter.mp ha
    exact mem_inter.mpr ⟨grow hj h₁,h₂⟩
  · intro j k hj
    apply card_le_card
    intro a ha
    obtain ⟨h₁,h₂⟩ := mem_sdiff.mp ha
    exact mem_sdiff.mpr ⟨grow hj h₁,h₂⟩

theorem cut_search (hi : i ∈ D) (G : Finset A) {P : ℕ → Finset A} (grow : Monotone P) :
    (4 * G.card ≤ 5 * hits G P i ∧ 4 * (P i).card ≤ 5 * hits G P i) ↔
      ∃ b, budget G.card b ∧ band D (hits G P) (misses G P) G.card b i := by
  have ht : hits G P i ≤ G.card := card_le_card inter_subset_right
  obtain ⟨hm,hf⟩ := monotone_counts G grow
  rw [← search hi hm hf ht]
  have h : hits G P i + misses G P i = (P i).card := by
    unfold hits misses
    rw [add_comm, card_sdiff_add_card_inter]
  unfold accept
  rw [h]

/-- The predicate can require exactly the proposed spelling, or any additional
admissibility test on this same interval. It need not be monotone. -/
theorem retain_decisions (G : Finset A) {P : ℕ → Finset A} (grow : Monotone P)
    (allowed : ℕ → Prop) :
    (∃ j ∈ D, allowed j ∧ 4 * G.card ≤ 5 * hits G P j ∧
                                4 * (P j).card ≤ 5 * hits G P j) ↔
    (∃ b, budget G.card b ∧ ∃ j ∈ D, band D (hits G P) (misses G P) G.card b j ∧ allowed j) := by
  constructor
  · rintro ⟨j,hj,chosen,good⟩
    obtain ⟨b,hb,hwin⟩ := (cut_search hj G grow).mp good
    exact ⟨b,hb,j,hj,hwin,chosen⟩
  · rintro ⟨b,hb,j,hj,hwin,chosen⟩
    exact ⟨j,hj,chosen,(cut_search hj G grow).mpr ⟨b,hb,hwin⟩⟩

/-- Precision can fail and then recover as the end moves right. -/
theorem nonmonotone :
    accept 24 20 5 ∧ ¬accept 24 20 6 ∧ accept 24 24 6 := by
  unfold accept
  omega

end EquiSymbol.StreamProjection
