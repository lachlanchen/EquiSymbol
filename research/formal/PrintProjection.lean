import Std
open scoped Classical

/-!
A reader normalizes *only* the observed cells. The source and receiver retain
the unmodified observations. No finite alphabet, learned weights, independence
or training distribution is assumed.
-/

namespace EquiSymbol.PrintProjection
variable {Ink : Type} {Pos : Type} {Plan : Type}

/-- Every issued pair maps to its chosen normal form. -/
def Fits (R : Ink → Ink → Prop) (v : Ink → Ink) : Prop :=
  ∀ a b, R a b → v a = b

def Compatible (R : Ink → Ink → Prop) : Prop :=
  ∀ a b c, R a b → R a c → b = c

/-- The exact obstruction when two editions reuse the same visible ink.
    Include all primary identity pairs in the relation. -/
theorem possible (R : Ink → Ink → Prop) :
    (∃ v, Fits R v) ↔ Compatible R := by
  constructor
  · rintro ⟨v,h⟩ a b c ab ac
    exact (h a b ab).symm.trans (h a c ac)
  · intro unique
    refine ⟨fun a => if h : ∃ b, R a b then Classical.choose h else a, ?_⟩
    intro a b hb
    have h : ∃ y, R a y := ⟨b,hb⟩
    simp only [dif_pos h]
    exact unique a _ b (Classical.choose_spec h) hb

/-- Retaining the input when no unique assignment exists extends a partial
    map. A primary target cannot change on repeated normalization. -/
theorem projection (R : Ink → Ink → Prop) (v : Ink → Ink)
    (home : ∀ a b, R a b → R b b)
    (fits : Fits R v) (keep : ∀ a, R a (v a) ∨ v a = a) :
    ∀ a, v (v a) = v a := by
  intro a
  rcases keep a with h|h
  · exact fits _ _ (home a _ h)
  · exact congrArg v h

/-- Applies to a reader which may inspect the whole image sequence. -/
theorem global_plan (R : Ink → Ink → Prop) (v : Ink → Ink)
    (fits : Fits R v) (f : (Pos → Ink) → Pos × Plan)
    (a b : Pos → Ink) (covers : ∀ i, R (a i) (b i)) :
    f (v ∘ a) = f b := by
  apply congrArg f
  funext i
  exact fits (a i) (b i) (covers i)

/-- Normalized choice, unnormalized value. A plan invariant to typography
    can transmit two different images. -/
theorem witness (v : Ink → Ink) (f : (Pos → Ink) → Pos × Plan)
    (a b : Pos → Ink) (same : v ∘ a = v ∘ b)
    (changed : a (f (v ∘ a)).1 ≠ b (f (v ∘ a)).1) :
    f (v ∘ a) = f (v ∘ b) ∧ a (f (v ∘ a)).1 ≠ b (f (v ∘ b)).1 := by
  constructor
  · exact congrArg f same
  · rw [← same]
    exact changed

/-- If two observed cells collapse, a question may still have an answer
    even when the direct glyph inverse is impossible. A particular global
    task is possible precisely if its target factors through the observation. -/
theorem task {History Evidence Answer : Type} [Nonempty Answer]
    (observe : History → Evidence) (want : History → Answer) :
    (∃ f : Evidence → Answer, ∀ h, f (observe h) = want h) ↔
    (∀ h k, observe h = observe k → want h = want k) := by
  constructor
  · rintro ⟨f,hf⟩ h k hEq
    rw [← hf h, ← hf k, hEq]
  · intro const
    refine ⟨fun e => if h : ∃ a, observe a = e then want (Classical.choose h)
                    else Classical.choice (inferInstance : Nonempty Answer), ?_⟩
    intro h
    have ex : ∃ a, observe a = observe h := ⟨h,rfl⟩
    simp only [dif_pos ex]
    exact const _ _ (Classical.choose_spec ex)

#print axioms possible
#print axioms projection
#print axioms global_plan
#print axioms witness
#print axioms task
end EquiSymbol.PrintProjection
