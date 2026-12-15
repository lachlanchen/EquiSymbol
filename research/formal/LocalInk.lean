import Std

/-! Local pairing of two ordered visual partitions. Endpoints are original
integer pixel coordinates. Interval centres below use twice their value. -/
namespace EquiSymbol.LocalInk

structure Cell where
  a : Int
  b : Int
  pos : a < b

def hit (x y : Cell) : Prop :=
  3 * (max x.b y.b - min x.a y.a) ≤ 5 * (min x.b y.b - max x.a y.a)

def before (x y : Cell) : Prop := x.b ≤ y.a

theorem symmetric {x y} (p : hit x y) : hit y x := by
  unfold hit at *
  omega

theorem more_than_half {x y} (p : hit x y) :
    x.b - x.a < 2 * (min x.b y.b - max x.a y.a) := by
  have h := x.pos
  unfold hit at p
  omega

theorem contains_center {x y} (p : hit x y) :
    2*y.a < x.a+x.b ∧ x.a+x.b < 2*y.b := by
  have d := more_than_half p
  omega

theorem disjoint_rivals {x y z} (p : hit x y) (q : hit x z) :
    ¬ before y z := by
  have u := contains_center p
  have v := contains_center q
  unfold before
  omega

def row (r : Cell → Prop) : Prop :=
  ∀ x y, r x → r y → x ≠ y → before x y ∨ before y x

theorem unique {r} (sep : row r) {x y z} (a : r y) (b : r z)
    (p : hit x y) (q : hit x z) : y = z := by
  by_cases e : y = z
  · exact e
  · rcases sep y z a b e with h|h
    · exact False.elim (disjoint_rivals p q h)
    · exact False.elim (disjoint_rivals q p h)

theorem no_cross {x u y v} (p : hit x y) (q : hit u v)
    (order : before x u) : ¬before v y := by
  have a := contains_center p
  have b := contains_center q
  have m := x.pos
  have n := u.pos
  unfold before at *
  omega

theorem ordered {r} (sep : row r) {x u y v} (a : r y) (b : r v)
    (p : hit x y) (q : hit u v) (h : before x u) : before y v := by
  by_cases e : y = v
  · subst v
    exact False.elim (disjoint_rivals (symmetric p) (symmetric q) h)
  · rcases sep y v a b e with k|k
    · exact k
    · exact False.elim (no_cross p q h k)

theorem advance {x y z} (ended : x.b ≤ y.b) (next : before y z) :
    ¬ hit x z := by
  intro h
  have a := contains_center h
  have b := x.pos
  unfold before at next
  omega

theorem unique_fails_at_half :
    2*(min (2:Int) 1 - max 0 0) = max 2 1 - min 0 0 ∧
    2*(min (2:Int) 2 - max 0 1) = max 2 2 - min 0 1 := by decide

#print axioms symmetric
#print axioms more_than_half
#print axioms contains_center
#print axioms disjoint_rivals
#print axioms unique
#print axioms no_cross
#print axioms ordered
#print axioms advance
#print axioms unique_fails_at_half
end EquiSymbol.LocalInk
