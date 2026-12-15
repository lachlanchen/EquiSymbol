import Mathlib.Logic.Equiv.Fin
import Mathlib.Data.Fintype.Card

/-! For fixed visible ink, a shared ordered bank and specified drawn sites,
one independent choice remains per collision class. The wire file carries a
separate occupancy mask, fingerprints and protection against copying errors. -/

namespace EquiSymbol.PrintChoices

def histories : List ℕ → Type
  | [] => Unit
  | m :: ms => Fin m × histories ms

def states : List ℕ → ℕ
  | [] => 1
  | m :: ms => states ms * m

def rank : (ns : List ℕ) → histories ns ≃ Fin (states ns)
  | [] => finOneEquiv.symm
  | m :: ms =>
    (Equiv.prodComm (Fin m) (histories ms)).trans
      (((rank ms).prodCongr (Equiv.refl (Fin m))).trans finProdFinEquiv)

theorem step (m : ℕ) (ms : List ℕ) (a : Fin m) (x : histories ms) :
    ((rank (m::ms)) (a, x)).val = a.val + m * ((rank ms) x).val := by
  simp only [rank]
  rfl

theorem recover (ns : List ℕ) (x : histories ns) :
    (rank ns).symm (rank ns x) = x := (rank ns).symm_apply_apply x

theorem canonical (ns : List ℕ) (r : Fin (states ns)) :
    rank ns ((rank ns).symm r) = r := (rank ns).apply_symm_apply r

theorem exact_capacity (ns : List ℕ) (b : ℕ) :
    (∃ f : histories ns → Fin (2^b), Function.Injective f) ↔ states ns ≤ 2^b := by
  constructor
  · rintro ⟨f, hf⟩
    have h := Fintype.card_le_of_injective (f ∘ (rank ns).symm)
      (hf.comp (rank ns).symm.injective)
    simpa using h
  · intro h
    refine ⟨fun x => Fin.castLE h (rank ns x), ?_⟩
    intro a c hab
    have hv := congrArg (@Fin.val (2^b)) hab
    exact (rank ns).injective (Fin.ext hv)

theorem pair_unreadable {A G : Type} (print : A → G) (read : G → A)
    {p q : A} (h : print p = print q) (hne : p ≠ q) :
    read (print p) ≠ p ∨ read (print q) ≠ q := by
  by_cases t : read (print p) = p
  · right
    rw [← h, t]
    exact hne
  · exact Or.inl t

#print axioms step
#print axioms recover
#print axioms canonical
#print axioms exact_capacity
#print axioms pair_unreadable

end EquiSymbol.PrintChoices
