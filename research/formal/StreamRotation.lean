import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fin.Basic

/-! A fixed-image rule and a fixed-position rule have different limitations.
Completely correct copying is compatible with question-dependent addresses
held constant across every rotation. -/
namespace EquiSymbol.Rotation
open Finset
variable {T S A : Type} [Fintype T] [DecidableEq A]

def hits (answer predict : T → A) : Finset T :=
  univ.filter (fun t => predict t = answer t)

/-- An injective gold sequence needs a different prediction for every hit. -/
theorem distinct_budget (gold response : T → A) (inj : Function.Injective gold) :
    (hits gold response).card ≤ (univ.image response).card := by
  have unique : Set.InjOn response (↑(hits gold response)) := by
    intro x hx y hy h
    have fx := (mem_filter.mp hx).2
    have fy := (mem_filter.mp hy).2
    exact inj (fx.symm.trans (h.trans fy))
  calc
    _ = ((hits gold response).image response).card := (card_image_iff.mpr unique).symm
    _ ≤ _ := card_le_card (image_subset_image (subset_univ _))

theorem single (gold : T → A) (inj : Function.Injective gold) (a : A) :
    (hits gold (fun _ => a)).card ≤ 1 := by
  have sub : (univ.image (fun _ : T => a)) ⊆ {a} := by
    intro t ht
    obtain ⟨x,_,hx⟩ := mem_image.mp ht
    exact mem_singleton.mpr hx.symm
  exact (distinct_budget _ _ inj).trans (by simpa using card_le_card sub)

def turn (s t : Fin 4) : Fin 4 := ⟨(s.val+t.val)%4, by omega⟩

theorem all_marks (s : Fin 4) : Function.Injective (turn s) := by
  intro a b eq
  apply Fin.ext
  have h := congrArg Fin.val eq
  simp only [turn] at h
  omega

theorem all_slots (t : Fin 4) : Function.Injective (fun s => turn s t) := by
  intro a b eq
  apply Fin.ext
  have h := congrArg Fin.val eq
  simp only [turn] at h
  omega

theorem preferred_picture (s : Fin 4) (mark : Fin 4 → A) (h : Function.Injective mark) (a : A) :
    (hits (fun t => mark (turn s t)) (fun _ => a)).card ≤ 1 :=
  single _ (h.comp (all_marks s)) a

theorem ignores_question (t : Fin 4) (whereAt : Bool → Fin 4)
    (different : Function.Injective whereAt) (mark : Fin 4 → A) (h : Function.Injective mark) (a : A) :
    (hits (fun q => mark (turn (whereAt q) t)) (fun _ => a)).card ≤ 1 :=
  single _ (h.comp ((all_slots t).comp different)) a

/-- The same address on every rotation suffices for an informed reader. -/
theorem fixed_location (whereAt : Bool → Fin 4) (mark : Fin 4 → A)
    (lookup : Bool → Fin 4) (correct : ∀ q, lookup q = whereAt q) (q : Bool) :
    (hits (fun t => mark (turn (whereAt q) t)) (fun t => mark (turn (lookup q) t))).card = 4 := by
  simp [hits,correct]

end EquiSymbol.Rotation
