import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Lattice
import Mathlib.Data.Fintype.Prod
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

/-!
The operating point maximizes whole sets, including empty answers.
A calibration item may be impossible (an unavailable visual prompt or a
required occurrence absent from the detector output). Such a row receives
zero credit at all thresholds. All comparisons include ties.
-/

namespace EquiSymbol.Concordance
noncomputable section

variable {I Q : Type}

def correct (s : I → ℝ) (wanted : I → Prop) (t : ℝ) : Prop :=
  ∀ i, t ≤ s i ↔ wanted i

theorem compatible (s : I → ℝ) (wanted : I → Prop) (t : ℝ) :
    correct s wanted t ↔
      (∀ i, wanted i → t ≤ s i) ∧ (∀ i, ¬ wanted i → s i < t) := by
  constructor
  · intro h
    exact ⟨fun i hi => (h i).mpr hi, fun i hi => lt_of_not_ge (fun le => hi ((h i).mp le))⟩
  · rintro ⟨h,k⟩ i
    exact ⟨fun le => by_contradiction fun hn => (not_lt.mpr le) (k i hn), h i⟩

/-- If the supervision distinguishes two visually indistinguishable positions
    no threshold on those scores can give a whole reply. -/
theorem collision (s : I → ℝ) (wanted : I → Prop) (t : ℝ) (i j : I)
    (a : wanted i) (b : ¬wanted j) (equal : s i = s j) : ¬correct s wanted t := by
  intro h
  exact b ((h j).mp (equal ▸ (h i).mpr a))

/-- Necessary multiplicity limit on a single normalized law with a null outcome. -/
theorem competition (m : Finset I) (p : I → ℝ) (null t : ℝ)
    (bounded : (∑ i ∈ m, p i) + null ≤ 1)
    (selected : ∀ i ∈ m, t ≤ p i) : (m.card : ℝ) * t + null ≤ 1 := by
  have h : (∑ _i ∈ m, t) ≤ ∑ i ∈ m, p i := Finset.sum_le_sum selected
  rw [Finset.sum_const, nsmul_eq_mul] at h
  linarith

/-- A feasible operating point is stable under perturbations smaller than
    both observed margins. Includes correctly empty outputs. -/
theorem stable (s r : I → ℝ) (wanted : I → Prop) (t ε : ℝ)
    (yes : ∀ i, wanted i → t + ε ≤ s i) (no : ∀ i, ¬wanted i → s i + ε < t)
    (drift : ∀ i, |s i - r i| ≤ ε) : correct r wanted t := by
  rw [compatible]
  constructor
  · intro i a
    linarith [(abs_le.mp (drift i)).2,yes i a]
  · intro i a
    linarith [(abs_le.mp (drift i)).1,no i a]

/-- The entire selected set, even an incorrect one, survives a serving port
    if every score is separated from the cut by more than its drift. -/
theorem transfer (s r : I → ℝ) (t : ℝ)
    (gap : ∀ i, |s i - r i| < |s i - t|) :
    ∀ i, t ≤ r i ↔ t ≤ s i := by
  intro i
  have small := abs_lt.mp (gap i)
  rcases le_or_gt t (s i) with h|h
  · rw [abs_of_nonneg (sub_nonneg.mpr h)] at small
    exact iff_of_true (by linarith) h
  · rw [abs_of_neg (sub_neg.mpr h)] at small
    exact iff_of_false (not_le.mpr (by linarith)) (not_le.mpr h)

/-- Weakest-positive thresholds are sufficient. For any real cut we find
    a larger cut at the weakest positive of a previously successful query,
    or a cut above every score. This retains every previously correct set.
    Unavailable items impose no restriction. -/
theorem snap [Fintype I] [Fintype Q]
    (s : Q → I → ℝ) (wanted : Q → I → Prop) (available : Q → Prop) (t : ℝ) :
    ∃ u : ℝ, t ≤ u ∧
      ((∀ q i, s q i < u) ∨
        ∃ q i, available q ∧ correct (s q) (wanted q) t ∧ wanted q i ∧
          s q i = u ∧ ∀ j, wanted q j → u ≤ s q j) ∧
      ∀ q, available q → correct (s q) (wanted q) t → correct (s q) (wanted q) u := by
  classical
  let C := Finset.univ.filter (fun a : Q × I =>
    available a.1 ∧ correct (s a.1) (wanted a.1) t ∧ wanted a.1 a.2)
  let f := fun a : Q × I => s a.1 a.2
  by_cases ne : C.Nonempty
  · obtain ⟨⟨q,i⟩,hc,hmin⟩ := Finset.exists_min_image C f ne
    obtain ⟨ha,hok,hi⟩ := (Finset.mem_filter.mp hc).2
    have lo : t ≤ s q i := (hok i).mpr hi
    have witness : ∀ r j, available r → correct (s r) (wanted r) t →
        wanted r j → s q i ≤ s r j := by
      intro r j ar kr wj
      exact hmin (r,j) (Finset.mem_filter.mpr ⟨Finset.mem_univ _,ar,kr,wj⟩)
    refine ⟨s q i,lo,Or.inr ⟨q,i,ha,hok,hi,rfl,fun j => witness q j ha hok⟩,?_⟩
    intro r ar kr j
    exact ⟨fun ge => (kr j).mp (lo.trans ge),witness r j ar kr⟩
  · let all := insert t (Finset.univ.image f)
    have hn : all.Nonempty := ⟨t,Finset.mem_insert_self _ _⟩
    let u := all.max' hn + 1
    have large : ∀ x ∈ all, x < u := by
      intro x hx
      have m := Finset.le_max' all x hx
      change x < all.max' hn + 1
      linarith
    have above : ∀ q i, s q i < u := fun q i =>
      large (f (q,i)) (Finset.mem_insert_of_mem (Finset.mem_image_of_mem f (Finset.mem_univ _)))
    refine ⟨u,(large t (Finset.mem_insert_self _ _)).le,Or.inl above,?_⟩
    intro q a h i
    refine iff_of_false (not_le.mpr (above q i)) ?_
    intro w
    exact ne ⟨(q,i),Finset.mem_filter.mpr ⟨Finset.mem_univ _,a,h,w⟩⟩

end
end EquiSymbol.Concordance
