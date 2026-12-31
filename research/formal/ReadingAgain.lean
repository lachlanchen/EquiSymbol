import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Card

/-!
What must survive between a photograph and a later question?

P indexes distinct decision functions on possible queries Q. The response
consists of the decision plus the original ink at each cited address. An address
can also denote a mark shown when inspecting the source. Each raw mark can
vary independently of the supplied proposal in this interchange model.
-/

namespace ReadingAgain

open scoped Classical
noncomputable section

variable {P Q A I G C : Type*} (act : P → Q → A) (shows : A → I → Prop)

def Reach (p : P) := { i : I // ∃ q, shows (act p q) i }

abbrev Record (G : Type*) := Σ p : P, Reach act shows p → G

def response (x : P × (I → G)) (q : Q) : A × (I → Option G) :=
  (act x.1 q, fun i => if shows (act x.1 q) i then some (x.2 i) else none)

def keep (x : P × (I → G)) : Record act shows G := ⟨x.1, fun i => x.2 i.val⟩

def restore (blank : G) (v : Record act shows G) : P × (I → G) :=
  (v.1, fun i => if h : ∃ q, shows (act v.1 q) i then v.2 ⟨i,h⟩ else blank)

theorem section_id (blank : G) (v : Record act shows G) :
    keep act shows (restore act shows blank v) = v := by
  rcases v with ⟨p, f⟩
  simp only [keep, restore]
  congr 1
  funext i
  exact dif_pos i.property

theorem replay (blank : G) (x : P × (I → G)) :
    response act shows (restore act shows blank (keep act shows x)) =
      response act shows x := by
  funext q
  apply Prod.ext
  · rfl
  · funext i
    by_cases h : shows (act x.1 q) i
    · have hh : ∃ z, shows (act x.1 z) i := ⟨q,h⟩
      simp [response, restore, keep, h, hh]
    · simp [response, restore, keep, h]

/-- All future visible responses determine this record, even if only a
different question exposes each of its raw positions. -/
theorem necessary (distinguish : Function.Injective act)
    (x y : P × (I → G)) (same : response act shows x = response act shows y) :
    keep act shows x = keep act shows y := by
  rcases x with ⟨p,u⟩
  rcases y with ⟨r,v⟩
  have pr : p = r := distinguish (funext fun q =>
    congrArg Prod.fst (congrFun same q))
  subst r
  simp only [keep]
  congr 1
  funext i
  obtain ⟨q, h⟩ := i.property
  have e := congrArg (fun z : A × (I → Option G) => z.2 i.val) (congrFun same q)
  simpa [response, h] using e

theorem exact_record (blank : G) (distinguish : Function.Injective act)
    (x y : P × (I → G)) :
    response act shows x = response act shows y ↔ keep act shows x = keep act shows y := by
  refine ⟨necessary act shows distinguish x y, fun h => ?_⟩
  have eq := congrArg (fun z => response act shows (restore act shows blank z)) h
  simpa only [replay] using eq

theorem encoding_injective (distinguish : Function.Injective act) (blank : G)
    (pack : P × (I → G) → C) (read : C → Q → A × (I → Option G))
    (ok : ∀ x, read (pack x) = response act shows x) :
    Function.Injective (pack ∘ restore act shows blank) := by
  intro v w h
  have hvw : response act shows (restore act shows blank v) =
      response act shows (restore act shows blank w) := by
    rw [← ok, ← ok]
    exact congrArg read h
  have k := necessary act shows distinguish _ _ hvw
  simpa only [section_id] using k

section

variable [Fintype P] [Fintype G] [Fintype C] [∀ p, Fintype (Reach act shows p)]

theorem attainable :
    Fintype.card (Record act shows G) =
      ∑ p, Fintype.card G ^ Fintype.card (Reach act shows p) := by
  simp only [Record, Fintype.card_sigma, Fintype.card_fun]

theorem lower (distinguish : Function.Injective act) (blank : G)
    (pack : P × (I → G) → C) (read : C → Q → A × (I → Option G))
    (ok : ∀ x, read (pack x) = response act shows x) :
    (∑ p, Fintype.card G ^ Fintype.card (Reach act shows p)) ≤ Fintype.card C := by
  rw [← attainable act shows]
  exact Fintype.card_le_of_injective _ (encoding_injective act shows distinguish blank pack read ok)

end
end
end ReadingAgain
