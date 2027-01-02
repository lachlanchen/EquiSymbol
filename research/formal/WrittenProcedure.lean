import Init

/-! Changing the numerals in a problem.

Keep the operation tree at each line fixed. Each operand has a nonempty
set of compatible references determined *before* testing a new example.
A reference denotes a numbered input, an earlier result or a constant.
A line evaluates the resulting vector of operand values. An undefined
operation fails. The observation includes the operands, not just the result.

The types can be padded for equations of different lengths. Padding leaves
use a single fixed dummy value and the line operation ignores their values.
-/
namespace EquiSymbol.WrittenProcedure

variable {I A V S : Type}

structure Line (I A V S : Type) where
  compatible : I → A → Prop
  lookup : S → A → V
  commit : S → (I → V) → Option S

def allowed (e : Line I A V S) (p : I → A) :=
  ∀ i, e.compatible i (p i)

def select (e : Line I A V S) (s : S) (p : I → A) : I → V :=
  fun i => e.lookup s (p i)

def constantColumns (e : Line I A V S) (s : S) (v : I → V) :=
  ∀ i a, e.compatible i a → e.lookup s a = v i

/-- Pointwise tests substitute for checking the product of all choices. -/
theorem columns_iff (e : Line I A V S) (s : S) (v : I → V)
    (p₀ : I → A) (h : allowed e p₀) :
    constantColumns e s v ↔ ∀ p, allowed e p → select e s p = v := by
  constructor
  · intro ok p hp
    funext i
    exact ok i (p i) (hp i)
  · intro ok i a ha
    letI : DecidableEq I := fun _ _ => Classical.propDecidable _
    let p := fun j => if j = i then a else p₀ j
    have hp : allowed e p := by
      intro j
      by_cases hj : j = i
      · subst j
        simpa [p] using ha
      · simpa [p, hj] using h j
    have hi := congrFun (ok p hp) i
    simpa [select, p] using hi

/-- One compatible assignment per line. -/
inductive Legal : List (Line I A V S) → List (I → A) → Prop
  | nil : Legal [] []
  | cons {e p es ps} : allowed e p → Legal es ps → Legal (e :: es) (p :: ps)

/-- Every selected operand and committed state is observable. -/
def run : S → List (Line I A V S) → List (I → A) → Option (List ((I → V) × S))
  | _, [], [] => some []
  | s, e :: es, p :: ps => do
      let v := select e s p
      let t ← e.commit s v
      let rest ← run t es ps
      return (v, t) :: rest
  | _, _, _ => none

/-- The local algorithm checks the compatible columns one at a time. -/
inductive Check : S → List (Line I A V S) → List ((I → V) × S) → Prop
  | nil (s) : Check s [] []
  | step {s t e es v vs} : (∃ p, allowed e p) → constantColumns e s v →
      e.commit s v = some t → Check t es vs → Check s (e :: es) ((v,t) :: vs)

/-- Exhaustive definition. Undefined programs count as failures. -/
def Forced (s : S) (es : List (Line I A V S)) (vs : List ((I → V) × S)) :=
  (∃ ps, Legal es ps) ∧ ∀ ps, Legal es ps → run s es ps = some vs

theorem realizable {s : S} {es : List (Line I A V S)} {vs}
    (h : Check s es vs) : ∃ ps, Legal es ps := by
  induction h with
  | nil => exact ⟨[], .nil⟩
  | step witness _ _ _ ih =>
    obtain ⟨p,hp⟩ := witness
    obtain ⟨ps,hps⟩ := ih
    exact ⟨_, .cons hp hps⟩

theorem sound {s : S} {es : List (Line I A V S)} {vs}
    (h : Check s es vs) : Forced s es vs := by
  refine ⟨realizable h, ?_⟩
  induction h with
  | nil =>
    intro ps hps
    cases hps
    rfl
  | @step s t e es v vs witness hv ok _ ih =>
    intro ps hps
    cases hps with
    | @cons _ p _ tail hp ht =>
      obtain ⟨p₀,hp₀⟩ := witness
      have eq := (columns_iff e s v p₀ hp₀).mp hv p hp
      simp [run, eq, ok, ih tail ht]

theorem expose {s : S} {e : Line I A V S} {es p ps vs}
    (h : run s (e :: es) (p :: ps) = some vs) :
    ∃ t rest, e.commit s (select e s p) = some t ∧ run t es ps = some rest ∧
      vs = (select e s p,t) :: rest := by
  cases step : e.commit s (select e s p) with
  | none => simp [run, step] at h
  | some t =>
    cases more : run t es ps with
    | none => simp [run, step, more] at h
    | some tail =>
      refine ⟨t, tail, rfl, more, ?_⟩
      simpa [run, step, more] using h.symm

theorem complete {s : S} {es : List (Line I A V S)} {vs}
    (h : Forced s es vs) : Check s es vs := by
  induction es generalizing s vs with
  | nil =>
    have he := h.2 [] .nil
    simp [run] at he
    subst vs
    exact .nil s
  | cons e es ih =>
    obtain ⟨⟨ps,hps⟩, hall⟩ := h
    cases hps with
    | @cons _ p _ tail hp ht =>
      obtain ⟨t, rest, step, _, eq⟩ := expose (hall _ (.cons hp ht))
      subst vs
      refine .step ⟨p, hp⟩ ((columns_iff e s _ p hp).mpr ?_) step (ih ?_)
      · intro q hq
        obtain ⟨_, _, _, _, same⟩ := expose (hall _ (.cons hq ht))
        exact (congrArg Prod.fst (List.cons.inj same).1).symm
      · refine ⟨⟨tail, ht⟩, ?_⟩
        intro qs hqs
        obtain ⟨t', rest', _, hr, same⟩ := expose (hall _ (.cons hp hqs))
        have he := List.cons.inj same
        have hstate := congrArg Prod.snd he.1
        change t = t' at hstate
        rw [hstate, he.2]
        exact hr

theorem exact_test (s : S) (es : List (Line I A V S)) (vs) :
    Check s es vs ↔ Forced s es vs := ⟨sound, complete⟩

theorem unique {s : S} {es : List (Line I A V S)} {vs ws}
    (a : Check s es vs) (b : Check s es ws) : vs = ws := by
  obtain ⟨p,hp⟩ := realizable a
  exact Option.some.inj (((sound a).2 p hp).symm.trans ((sound b).2 p hp))

end EquiSymbol.WrittenProcedure
