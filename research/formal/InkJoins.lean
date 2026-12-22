import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Data.Fintype.BigOperators

/-!
Distribute t grey levels at one pixel of a shaped line, in logical order.
q > 0 is total coverage of individually drawn clusters. u is a prefix of
these coverages. All error bounds use unscaled integer arithmetic.
-/
namespace EquiSymbol.InkJoins

def share (t q u : ℕ) : ℕ := (2*u*t + q) / (2*q)

def part (t q u v : ℕ) : ℕ := share t q v - share t q u

theorem nearest (t q u : ℕ) (hq : 0 < q) :
    2*q * share t q u ≤ 2*u*t + q ∧ 2*u*t < 2*q * share t q u + q := by
  have pos : 0 < 2*q := by omega
  have lo := Nat.div_mul_le_self (2*u*t + q) (2*q)
  have hi : 2*u*t + q < ((2*u*t + q)/(2*q)+1)*(2*q) := by
    apply (Nat.div_lt_iff_lt_mul pos).mp
    omega
  unfold share
  rw [Nat.add_mul, Nat.one_mul] at hi
  rw [Nat.mul_comm (2*q)]
  omega

theorem monotone (t q u v : ℕ) (h : u ≤ v) :
    share t q u ≤ share t q v := by
  exact Nat.div_le_div_right (Nat.add_le_add_right
    (Nat.mul_le_mul_right t (Nat.mul_le_mul_left 2 h)) q)

theorem integer (t q u n : ℕ) (hq : 0 < q) (h : u*t = q*n) :
    share t q u = n := by
  obtain ⟨lo,hi⟩ := nearest t q u hq
  by_contra ne
  rcases lt_or_gt_of_ne ne with lt|gt
  · have k := Nat.mul_le_mul_left q (Nat.succ_le_of_lt lt)
    nlinarith
  · have k := Nat.mul_le_mul_left q (Nat.succ_le_of_lt gt)
    nlinarith

theorem empty (t q : ℕ) (hq : 0 < q) : share t q 0 = 0 :=
  integer t q 0 0 hq (by simp)

theorem full (t q : ℕ) (hq : 0 < q) : share t q q = t :=
  integer t q q t hq rfl

theorem no_mark (t q u : ℕ) : part t q u u = 0 := by simp [part]

theorem fuse (t q u v w : ℕ) (h : u ≤ v) (k : v ≤ w) :
    part t q u v + part t q v w = part t q u w := by
  have := monotone t q u v h
  have := monotone t q v w k
  unfold part
  omega

def mass (t q u : ℕ) : List ℕ → ℕ
  | [] => 0
  | g :: gs => part t q u (u+g) + mass t q (u+g) gs

theorem interval (t q u : ℕ) (gs : List ℕ) :
    mass t q u gs = part t q u (u + gs.sum) := by
  induction gs generalizing u with
  | nil => simp [mass, no_mark]
  | cons a gs ih =>
    rw [mass, ih, fuse _ _ _ _ _ (by omega) (by omega), List.sum_cons, Nat.add_assoc]

theorem conservative (t : ℕ) (gs : List ℕ) (h : 0 < gs.sum) :
    mass t gs.sum 0 gs = t := by
  rw [interval, part, Nat.zero_add, full _ _ h, empty _ _ h, Nat.sub_zero]

theorem single_pixel (t q u v : ℕ) (h : u ≤ v) (k : v ≤ q) (hq : 0 < q) :
    part t q u v ≤ t := by
  have := monotone t q v q k
  have := monotone t q u v h
  rw [part]
  have e := full t q hq
  omega

theorem sharp : ∀ r : ℕ, ¬ (2*2*r < 2*1*1 + 2 ∧ 2*1*1 < 2*2*r + 2) := by
  intro r
  omega

end EquiSymbol.InkJoins
