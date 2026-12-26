import Mathlib.Data.List.Basic
import Mathlib.Data.Finset.Card

/-! A writer may erase a suffix before writing anew. The cost is the number of
already displayed cells that must be reopened. Work on normalized cells and
ignore future decoding restrictions, so impossibility bounds are optimistic. -/
namespace EquiSymbol.AnswerExtent

variable {α ι σ τ : Type*}

def Revisable (d : ℕ) (x y : List α) : Prop :=
  ∃ a b c : List α, x = a ++ b ∧ y = a ++ c ∧ b.length ≤ d

def Survives (d : ℕ) (x y : List α) : Prop :=
  ∃ w, y = x.take (x.length - d) ++ w

/-- The exact language of a writer with a bounded rewind. -/
theorem exact_test (x y : List α) (d : ℕ) :
    Revisable d x y ↔ Survives d x y := by
  constructor
  · rintro ⟨a,b,c,rfl,rfl,h⟩
    let n := (a ++ b).length - d
    have k : n ≤ a.length := by simp only [n,List.length_append]; omega
    refine ⟨a.drop n ++ c, ?_⟩
    change a ++ c = (a ++ b).take n ++ (a.drop n ++ c)
    rw [List.take_append_of_le_length k, ← List.append_assoc, List.take_append_drop]
  · rintro ⟨w,rfl⟩
    refine ⟨x.take (x.length - d),x.drop (x.length - d),w,
      (List.take_append_drop _ _).symm, rfl, ?_⟩
    rw [List.length_drop]
    omega

theorem append_only (x y : List α) :
    Revisable 0 x y ↔ ∃ w, y = x ++ w := by
  simp [exact_test,Survives]

theorem rewind_all (x y : List α) : Revisable x.length x y :=
  ⟨[],x,y,rfl,rfl,le_rfl⟩

theorem prepend_after_rewind (a x b : List α) :
    Revisable x.length x (a ++ x ++ b) := rewind_all _ _

theorem strict_cost (d : ℕ) (a b : α) (ha : a ≠ b) (x y : List α) :
    Revisable d (a::x) (b::y) ↔ (a::x).length ≤ d := by
  constructor
  · rintro ⟨h,v,w,hv,hw,H⟩
    cases h with
    | nil => simpa [hv] using H
    | cons c z =>
      have h1 : a = c := (List.cons.inj hv).1
      have h2 : b = c := (List.cons.inj hw).1
      exact (ha (h1.trans h2.symm)).elim
  · intro h
    exact ⟨[], a::x, b::y,rfl,rfl,h⟩

/-- An upper bound on *whole articles*, keeping all questions and layouts
together. No independence of the individual readings is assumed. -/
theorem finite_ceiling (pages : Finset ι) (draft actual target : ι → σ → List α)
    (d : ℕ) (legal : ∀ i s, Revisable d (draft i s) (actual i s))
    [DecidablePred (fun i => ∀ s, actual i s = target i s)]
    [DecidablePred (fun i => ∀ s, Survives d (draft i s) (target i s))] :
    (pages.filter (fun i => ∀ s, actual i s = target i s)).card ≤
      (pages.filter (fun i => ∀ s, Survives d (draft i s) (target i s))).card := by
  apply Finset.card_le_card
  intro i hi
  obtain ⟨ip,hp⟩ := Finset.mem_filter.mp hi
  refine Finset.mem_filter.mpr ⟨ip, fun s => ?_⟩
  rw [← hp s, ← exact_test]
  exact legal i s

/-- If two first readings are identical after painting, a deterministic reader
cannot respond to exchanging those readings. The page is held fixed. -/
theorem exchange (see : σ → τ) (read : ι → τ → List α) (i : ι) (x y : σ)
    (same : see x = see y) : read i (see x) = read i (see y) := congrArg (read i) same

/-- A deterministic first pass creates no new information for an unrestricted
decoder of the full input. The restriction to the physical writer matters. -/
theorem full_input (draft : ι → σ) (see : σ → τ) (read : ι → τ → List α) :
    ∃ f : ι → List α, ∀ i, f i = read i (see (draft i)) :=
  ⟨fun i => read i (see (draft i)),fun _ => rfl⟩

end EquiSymbol.AnswerExtent
