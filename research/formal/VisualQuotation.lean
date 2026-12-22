import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.Card
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
Fix a request and the visible headers of its page. A spot is an address.
Test quotation by replacing the entire payload at each address by a
binary mark. The replacement may merge formerly distinct payloads.
-/
noncomputable section
open Finset
open scoped Classical
namespace EquiSymbol.VisualQuotation

variable {I X Y : Type}

abbrev Copy (I : Type) := (X : Type) → (I → X) → X

def binary (r : Copy I) : Prop :=
  ∀ (X : Type) (v : I → X) (b : X → Bool), b (r X v) = r Bool (b ∘ v)

def test (a x : X) : Bool := decide (x = a)

theorem projection (r : Copy I) (h : binary r) (v : I → X) :
    r X v = v (r I id) := by
  have hv := h X v (test (v (r I id)))
  have hi := h I id (test (v (r I id)) ∘ v)
  have ht : test (v (r I id)) (r X v) = test (v (r I id)) (v (r I id)) :=
    hv.trans hi.symm
  simpa [test] using ht

theorem relabel (r : Copy I) (h : binary r) (v : I → X) (f : X → Y) :
    f (r X v) = r Y (f ∘ v) := by
  rw [projection r h v, projection r h (f ∘ v)]
  rfl

theorem unique_spot (r : Copy I) :
    binary r ↔ ∃! i : I, ∀ (X : Type) (v : I → X), r X v = v i := by
  constructor
  · intro h
    refine ⟨r I id, fun _ v => projection r h v, ?_⟩
    exact fun i hi => (hi I id).symm
  · rintro ⟨i, ht, _⟩ X v b
    rw [ht X v, ht Bool (b ∘ v)]
    rfl

/- Renaming alone cannot detect a rule which depends on aliases. -/
def plural : Copy (Fin 3) := fun _ v => if v 0 = v 1 then v 0 else v 2

theorem rename_only (v : Fin 3 → X) (f : X → Y) (hf : Function.Injective f) :
    f (plural X v) = plural Y (f ∘ v) := by
  by_cases h : v 0 = v 1 <;> simp [plural, h, hf.eq_iff]

theorem merges_matter : ¬ binary plural := by
  intro h
  have a := h (Fin 3) id (fun i => decide (i = 2))
  norm_num [plural] at a
  exact (by decide : ¬ (¬ ((0 : Fin 3) = 2 ↔ (1 : Fin 3) = 2) ∨ (0 : Fin 3) = 2)) a

abbrev Reader (I : Type) := (X : Type) → [Fintype X] → (I → X) → X → ℝ

variable [Fintype I] [Fintype X] [Fintype Y]

def event (p : X → ℝ) (b : X → Bool) : ℝ :=
  ∑ x, if b x then p x else 0

def mass (p : I → ℝ) (v : I → X) (x : X) : ℝ := event p (test x ∘ v)

theorem one (p : X → ℝ) (x : X) : event p (test x) = p x := by
  simp [event, test]

theorem combine (p : I → ℝ) (v : I → X) (b : X → Bool) :
    event (mass p v) b = event p (b ∘ v) := by
  simp only [event, mass, test, Function.comp_apply, decide_eq_true_eq]
  rw [show (∑ x, if b x then ∑ i, if v i = x then p i else 0 else 0) =
    ∑ x, ∑ i, if v i = x then (if b x then p i else 0) else 0 by
      apply sum_congr rfl
      intro x _
      cases b x <;> simp]
  rw [sum_comm]
  simp

theorem normalized (p : I → ℝ) (v : I → X) (h : ∑ i, p i = 1) :
    ∑ x, mass p v x = 1 := by
  simpa [event, h] using combine p v (fun _ => true)

def consistent (r : Reader I) (eps : ℝ) : Prop :=
  ∀ (X : Type) [Fintype X] (v : I → X) (b : X → Bool),
    |event (r X v) b - r Bool (b ∘ v) true| ≤ eps

theorem event_bound (r : Reader I) (eps : ℝ) (h : consistent r eps)
    (v : I → X) (b : X → Bool) :
    |event (r X v) b - event (mass (r I id) v) b| ≤ 2 * eps := by
  rw [combine]
  have a := abs_le.mp (h X v b)
  have c : |event (r I id) (b ∘ v) - r Bool (b ∘ v) true| ≤ eps := h I id (b ∘ v)
  have d := abs_le.mp c
  exact abs_le.mpr ⟨by linarith, by linarith⟩

theorem exact_law (r : Reader I) (h : consistent r 0) (v : I → X) :
    r X v = mass (r I id) v := by
  funext x
  have a := event_bound r 0 h v (test x)
  rw [one, one, mul_zero] at a
  exact sub_eq_zero.mp (abs_nonpos_iff.mp a)

theorem pointer_consistent (p : I → ℝ) :
    consistent (fun _ _ v => mass p v) 0 := by
  intro X _ v b
  change |event (mass p v) b - mass p (b ∘ v) true| ≤ 0
  rw [combine]
  have hh : test true ∘ b ∘ v = b ∘ v := by
    funext i
    simp [test]
  simp [mass, hh]

theorem unique_law (r : Reader I) :
    consistent r 0 ↔ ∃! p : I → ℝ, ∀ (X : Type) [Fintype X] (v : I → X),
      r X v = mass p v := by
  constructor
  · intro h
    refine ⟨r I id, fun _ _ v => exact_law r h v, ?_⟩
    intro p hp
    rw [hp I id]
    funext i
    exact (one p i).symm
  · rintro ⟨p, hp, _⟩ X _ v b
    rw [hp X v, hp Bool (b ∘ v)]
    exact pointer_consistent p X v b

omit [Fintype X] in
theorem excluded (p : I → ℝ) (v : I → X) (x : X)
    (h : ∀ i, v i ≠ x) : mass p v x = 0 := by
  simp [mass, event, test, h]

theorem unsupported (r : Reader I) (eps : ℝ) (h : consistent r eps)
    (v : I → X) (x : X) (hx : ∀ i, v i ≠ x) :
    |r X v x| ≤ 2 * eps := by
  have a := event_bound r eps h v (test x)
  rwa [one, one, excluded _ _ _ hx, sub_zero] at a

/- With payload independence built into the reader, a separating family
   of binary codes is enough. No such assumption is needed above. -/
variable {K : Type}

omit [Fintype I] in
theorem coded_probe (tag : I → K → Bool) (ht : Function.Injective tag)
    (picked target : I) :
    (∀ k, tag picked k = tag target k) ↔ picked = target := by
  exact ⟨fun h => ht (funext h), fun h _ => by rw [h]⟩

theorem probe_cost [Fintype K] (tag : I → K → Bool) (h : Function.Injective tag) :
    Fintype.card I ≤ 2 ^ Fintype.card K := by
  simpa using Fintype.card_le_of_injective tag h

theorem coded_error [Fintype K] (tag : I → K → Bool) (ht : Function.Injective tag)
    (p : I → ℝ) (pos : ∀ i, 0 ≤ p i) (target : I) :
    (∑ i, if i = target then 0 else p i) ≤
    ∑ k, ∑ i, if tag i k = tag target k then 0 else p i := by
  rw [sum_comm (s := (univ : Finset K))]
  apply sum_le_sum
  intro i _
  have hn (k : K) (_ : k ∈ univ) :
      (0 : ℝ) ≤ if tag i k = tag target k then 0 else p i := by
    split <;> simp [pos]
  split
  · exact sum_nonneg hn
  · rename_i ne
    obtain ⟨k, bad⟩ := not_forall.mp (mt (coded_probe tag ht i target).mp ne)
    simpa [bad] using single_le_sum hn (mem_univ k)

end EquiSymbol.VisualQuotation
