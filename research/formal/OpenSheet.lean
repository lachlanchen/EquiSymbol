import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.BigOperators

/-!
What must a visual reader keep before the question arrives?
Pages may include arbitrary prior drawings. The answer type can be the
whole glyph stream with its stop. No candidate answers are supplied.
-/
namespace EquiSymbol.OpenSheet

variable {P Q S A X : Type}

/-- An exact code exists precisely when two pages with the same code
    have identical response functions on every allowed question. -/
theorem enough [Nonempty A] (ask : P → Q → A) (read : P → S) :
    (∃ dec : S → Q → A, ∀ p q, dec (read p) q = ask p q) ↔
    ∀ p t, read p = read t → ∀ q, ask p q = ask t q := by
  classical
  constructor
  · rintro ⟨d, h⟩ p t eq q
    rw [← h, ← h, eq]
  · intro h
    let d : S → Q → A := fun s q =>
      if a : ∃ p, read p = s then ask a.choose q else Classical.arbitrary A
    refine ⟨d, ?_⟩
    intro p q
    have ok : ∃ t, read t = read p := ⟨p,rfl⟩
    simp only [d, dif_pos ok]
    exact h _ p ok.choose_spec q

/-- Every exact reader needs at least as many states as distinct
    response functions. No lower bound on computation is implied. -/
theorem necessary (ask : P → Q → A) (read : P → S) (dec : S → Q → A)
    (ok : ∀ p q, dec (read p) q = ask p q)
    [Fintype (Set.range ask)] [Fintype S] :
    Fintype.card (Set.range ask) ≤ Fintype.card S := by
  classical
  let f : Set.range ask → S := fun a => read a.property.choose
  have h (a : Set.range ask) : dec (f a) = a.val := by
    change dec (read a.property.choose) = a.val
    rw [show dec (read a.property.choose) = ask a.property.choose from funext (ok _)]
    exact a.property.choose_spec
  apply Fintype.card_le_of_injective f
  intro a b hab
  exact Subtype.ext ((h a).symm.trans ((congrArg dec hab).trans (h b)))

/-- The set of distinct response functions itself attains this bound. -/
theorem attainable (ask : P → Q → A) :
    ∃ (read : P → Set.range ask) (dec : Set.range ask → Q → A),
      ∀ p q, dec (read p) q = ask p q := by
  exact ⟨fun p => ⟨ask p,p,rfl⟩, fun f => f.val, fun _ _ => rfl⟩

/-- Independent requests can share the prefix in exact arithmetic.
    Each fork gets the same immutable state. The answer map may include
    arbitrary deterministic generation and a limit. -/
theorem replay (step : S → X → S) (start : S) (page : List X)
    (ask : Q → List X) (out : S → A) (requests : List Q) :
    requests.map (fun q => out ((page ++ ask q).foldl step start)) =
    requests.map (fun q => out ((ask q).foldl step (page.foldl step start))) := by
  simp only [List.foldl_append]

/-- Asking for any one original glyph makes the state injective,
    even if no single request ever asks for the whole page. -/
theorem any_glyph (read : (Q → A) → S) (dec : S → Q → A)
    (ok : ∀ p q, dec (read p) q = p q) : Function.Injective read := by
  intro p t same
  funext q
  rw [← ok p q, ← ok t q, same]

end EquiSymbol.OpenSheet
