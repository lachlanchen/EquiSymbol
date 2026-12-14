import Mathlib.Data.Fintype.Card
import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith

/-!
Whole-shape decisions. The indices here are ranks of distinct ink arrays,
not character addresses. All bounds also hold after restricting the bank.
-/
namespace EquiSymbol.Impressions
open Finset

abbrev Site := Fin 4

def coordinate (a b : ℕ) (k : Site) : ℕ :=
  if k.val = 0 then a else if k.val = 1 then b
  else if k.val = 2 then (a + b) % 223 else (a + 2 * b) % 223

def digit (r : ℕ) := coordinate (r / 223) (r % 223)

theorem bounded {r : ℕ} (hr : r < 223 * 223) (i : Site) :
    digit r i < 223 := by
  unfold digit coordinate
  split_ifs <;> omega

theorem bounds_two {a b c d : ℕ}
    (ha : a < 223) (hb : b < 223) (hc : c < 223) (hd : d < 223)
    {i j : Site} (ij : i ≠ j)
    (pi : coordinate a b i = coordinate c d i)
    (pj : coordinate a b j = coordinate c d j) : a = c ∧ b = d := by
  fin_cases i <;> fin_cases j <;> simp [coordinate] at ij pi pj <;> omega

/-- Concrete injectivity for the deployed four projections. -/
theorem two_symbols {u v : ℕ} (hu : u < 223 * 223) (hv : v < 223 * 223)
    {i j : Site} (ij : i ≠ j) (pi : digit u i = digit v i)
    (pj : digit u j = digit v j) : u = v := by
  unfold digit at pi pj
  have h := bounds_two (by omega) (by omega) (by omega) (by omega) ij pi pj
  omega

theorem agree_at_most_once {u v : ℕ} (hu : u < 223 * 223) (hv : v < 223 * 223)
    (ne : u ≠ v) (s : Finset Site) :
    (s.filter fun j => digit u j = digit v j).card ≤ 1 := by
  apply Finset.card_le_one.mpr
  intro i hi j hj
  by_contra hn
  exact ne (two_symbols hu hv hn (mem_filter.mp hi).2 (mem_filter.mp hj).2)

def mistakes (s : Finset Site) (y : Site → ℕ) (u : ℕ) :=
  (s.filter fun j => digit u j ≠ y j).card

/-- With erasures outside s, |s| > 1 + twice the substitutions suffices.
No independence assumption about the corruption is required. -/
theorem uniquely_decoded {u v : ℕ} (hu : u < 223 * 223) (hv : v < 223 * 223)
    (s : Finset Site) (y : Site → ℕ)
    (small : 2 * mistakes s y u + 1 < s.card)
    (other : mistakes s y v ≤ mistakes s y u) : u = v := by
  by_contra ne
  let good := s.filter fun j => digit u j = digit v j
  let bad := s.filter fun j => digit u j ≠ y j
  let also := s.filter fun j => digit v j ≠ y j
  have cover : s ⊆ good ∪ (bad ∪ also) := by
    intro j hj
    by_cases p : digit u j = y j
    · by_cases q : digit v j = y j
      · exact mem_union_left _ (mem_filter.mpr ⟨hj, p.trans q.symm⟩)
      · exact mem_union_right _ (mem_union_right _ (mem_filter.mpr ⟨hj, q⟩))
    · exact mem_union_right _ (mem_union_left _ (mem_filter.mpr ⟨hj,p⟩))
  have h₀ : good.card ≤ 1 := agree_at_most_once hu hv ne s
  have h₁ : s.card ≤ good.card + (bad.card + also.card) :=
    (card_le_card cover).trans ((card_union_le _ _).trans
      (Nat.add_le_add_left (card_union_le _ _) _))
  change 2 * bad.card + 1 < s.card at small
  change also.card ≤ bad.card at other
  omega

theorem one_error {u v : ℕ} (hu : u < 48348) (hv : v < 48348) (y : Site → ℕ)
    (small : mistakes univ y u ≤ 1)
    (other : mistakes univ y v ≤ mistakes univ y u) : u = v := by
  apply uniquely_decoded (by omega) (by omega) univ y _ other
  have total : (univ : Finset Site).card = 4 := by decide
  omega

noncomputable section
variable {K : Type} [Fintype K] [DecidableEq K]

def wrong (p : K → ℝ) (a : K) := ∑ i, p i * (if i = a then 0 else 1)

theorem whole_risk (p : K → ℝ) (a : K) : wrong p a = (∑ i, p i) - p a := by
  have decomp : ∀ i, p i * (if i = a then (0 : ℝ) else 1) =
      p i - (if i = a then p i else 0) := by
    intro i
    split_ifs <;> simp
  simp [wrong, decomp, sum_sub_distrib]

theorem prefer_mode (p : K → ℝ) (a b : K) : wrong p a ≤ wrong p b ↔ p b ≤ p a := by
  rw [whole_risk, whole_risk]
  exact sub_le_sub_iff_left _

def score (l : Site → ℕ → ℝ) (u : ℕ) := ∑ i, l i (digit u i)

/-- A cheap sufficient certificate. For each site subtract the best competing
symbol from the proposed symbol. These four margins may include negatives.
An alternative can avoid at most the largest positive margin. -/
theorem score_bound {u v : ℕ} (hu : u < 223 * 223) (hv : v < 223 * 223)
    (different : u ≠ v) (l : Site → ℕ → ℝ)
    (margin : Site → ℝ) (m : ℝ) (nonnegative : 0 ≤ m)
    (upper : ∀ i, margin i ≤ m)
    (bound : ∀ i k, k < 223 → k ≠ digit u i →
        margin i ≤ l i (digit u i) - l i k) :
    (∑ i, margin i) - m ≤ score l u - score l v := by
  let eqs := univ.filter fun i : Site => digit u i = digit v i
  have cap : ((eqs.card : ℝ) ≤ 1) := by
    have h : eqs.card ≤ 1 := agree_at_most_once hu hv different univ
    exact_mod_cast h
  have penalty : (∑ i : Site, if digit u i = digit v i then m else 0) ≤ m := by
    rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
    exact mul_le_of_le_one_left nonnegative cap
  have step : ∀ i, margin i - (if digit u i = digit v i then m else 0) ≤
      l i (digit u i) - l i (digit v i) := by
    intro i
    by_cases eq : digit u i = digit v i
    · rw [if_pos eq, eq, sub_self]
      exact sub_nonpos.mpr (upper i)
    · rw [if_neg eq, sub_zero]
      exact bound i _ (bounded hv i) (Ne.symm eq)
  have h := Finset.sum_le_sum (s := univ) (fun i _ => step i)
  rw [sum_sub_distrib, sum_sub_distrib] at h
  exact (sub_le_sub_left penalty _).trans h

end
end EquiSymbol.Impressions
