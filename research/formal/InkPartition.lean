import Std

/-! Integer pixel boundaries of two strictly increasing partitions of a line.
An acceptable match must be close compared with the nearest *distinct*
boundary on either side. No image content or recognition assumptions. -/
namespace EquiSymbol.InkPartition

abbrev Cuts := Int → Prop

def Near (A : Cuts) (x y : Int) : Prop :=
  A x ∧ ∀ t, A t → t ≠ x →
    4 * max (x - y) (y - x) ≤ max (t - x) (x - t)

def Matched (A B : Cuts) (x y : Int) : Prop := Near A x y ∧ Near B y x

variable {A B : Cuts} {x x' y y' : Int}

theorem same (a : A x) (b : B x) : Matched A B x x := by
  constructor
  · refine ⟨a, ?_⟩
    intros
    omega
  · refine ⟨b, ?_⟩
    intros
    omega

theorem flip (h : Matched A B x y) : Matched B A y x := ⟨h.2, h.1⟩

theorem ordered (h : Matched A B x y) (k : Matched A B x' y')
    (lt : x < x') : y < y' := by
  have p := h.1.2 x' k.1.1 (by omega)
  have q := k.1.2 x h.1.1 (by omega)
  omega

theorem functional (h : Matched A B x y) (k : Matched A B x y') : y = y' := by
  by_cases u : y < y'
  · exact False.elim ((Int.lt_irrefl _) (ordered (flip h) (flip k) u))
  by_cases v : y' < y
  · exact False.elim ((Int.lt_irrefl _) (ordered (flip k) (flip h) v))
  omega

/- When unequal proposals fail to pair, advancing only the earlier
one cannot lose a feasible match of it with a later boundary. -/
theorem discard (h : x < y) (b : B y) (lt : y < y') :
    ¬ Matched A B x y' := by
  intro k
  have q := k.2.2 y b (by omega)
  omega

theorem intersection_bound (h : Matched A B x y) (k : Matched A B x' y')
    (lt : x < x') :
    3 * (max x' y' - min x y) ≤ 5 * (min x' y' - max x y) := by
  have u := ordered h k lt
  have _p := h.1.2 x' k.1.1 (by omega)
  have q := k.1.2 x h.1.1 (by omega)
  have r := h.2.2 y' k.2.1 (by omega)
  have s := k.2.2 y h.2.1 (by omega)
  omega

theorem sharp : 3 * (max (4:Int) 5 - min 0 1) = 5 * (min (4:Int) 5 - max 0 1) := by decide

/-- Keeping the exact common cuts gives the finest common coarsening. -/
def Coarser (C A : Cuts) : Prop := ∀ i, C i → A i

theorem finest (A B C : Cuts) :
    Coarser C (fun i => A i ∧ B i) ↔ Coarser C A ∧ Coarser C B := by
  constructor
  · intro h
    exact ⟨fun i z => (h i z).1, fun i z => (h i z).2⟩
  · rintro ⟨a,b⟩ i h
    exact ⟨a i h,b i h⟩

#print axioms same
#print axioms flip
#print axioms ordered
#print axioms functional
#print axioms discard
#print axioms intersection_bound
#print axioms sharp
#print axioms finest
end EquiSymbol.InkPartition
