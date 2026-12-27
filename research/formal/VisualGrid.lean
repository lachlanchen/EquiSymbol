import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

noncomputable section
open Finset


/-! A shorter list of lengths. Work first with arbitrary nonnegative
mass at each address and outcome. For F1 the mass is the probability
of the outcome at each true site and zero outside that set. -/
namespace EquiSymbol.VisualGrid
variable {I Ω : Type} [DecidableEq I]
def top (f : I → ℝ) (b a : Finset I) :=
  ∀ i ∈ b, ∀ j ∈ a \ b, f j ≤ f i

omit [DecidableEq I] in
theorem cross (f : I → ℝ) (a b : Finset I)
    (h : ∀ i ∈ b, ∀ j ∈ a, f j ≤ f i) :
    (b.card:ℝ) * ∑ i ∈ a, f i ≤ (a.card:ℝ) * ∑ i ∈ b, f i := by
  calc
    _ = ∑ _ ∈ b, ∑ i ∈ a, f i := by simp
    _ ≤ ∑ j ∈ b, ∑ _ ∈ a, f j :=
      sum_le_sum fun j hj => sum_le_sum fun i hi => h j hj i hi
    _ = _ := by rw [sum_comm]; simp

/-- Ranking by the inner product for a given length maximizes the score
of any prefix of that length. Ties can be chosen in reading order. -/
theorem fixed_size (f : I → ℝ) (a b : Finset I)
    (size : a.card = b.card) (h : top f b a) :
    ∑ i ∈ a, f i ≤ ∑ i ∈ b, f i := by
  have he : (a \ b).card = (b \ a).card := by
    exact card_sdiff_comm size
  have p := cross f (a \ b) (b \ a) fun j hj => h j (mem_sdiff.mp hj).1
  have q : ∑ i ∈ a \ b, f i ≤ ∑ i ∈ b \ a, f i := by
    rcases eq_or_ne (a \ b) ∅ with hz | hn
    · have zz : b \ a = ∅ := card_eq_zero.mp (by rw [← he,hz]; simp)
      simp [hz,zz]
    · rw [← he] at p
      have hp : (0:ℝ) < (a \ b).card :=
        by exact_mod_cast card_pos.mpr (nonempty_iff_ne_empty.mpr hn)
      exact le_of_mul_le_mul_left p hp
  have c := sum_inter_add_sum_diff a b f
  have d := sum_inter_add_sum_diff b a f
  rw [inter_comm] at d
  linarith

/-- Selecting the best l of the k addresses under *short* scores suffices. -/
theorem fraction (f : I → ℝ) (a b : Finset I) (sub : b ⊆ a) (h : top f b a) :
    (b.card:ℝ) * ∑ i ∈ a, f i ≤ (a.card:ℝ) * ∑ i ∈ b, f i := by
  have p := cross f (a \ b) b h
  rw [card_sdiff sub, Nat.cast_sub (card_le_card sub)] at p
  rw [← sum_sdiff sub]
  linarith

def z (l k u : ℝ) := l*(u-k)+k*(k-l)
def weight (l k u : ℝ) := l*(u-k)/z l k u
def floorScore (l k u : ℝ) := z l k u/(k*(u-l))

variable {l k u m : ℝ}

theorem balance (pl : 0 < l) (lk : l < k) (ku : k < u) :
    0 ≤ weight l k u ∧ weight l k u ≤ 1 := by
  have pk := pl.trans lk
  have x := sub_pos.mpr lk
  have y := sub_pos.mpr ku
  have pz : 0 < z l k u := by unfold z; positivity
  unfold weight
  constructor
  · positivity
  · rw [div_le_iff₀ pz, one_mul]
    exact le_add_of_nonneg_right (mul_nonneg pk.le x.le)

/-- The *same* mixture of the two sizes works for every reference
length. The residual is a square, with equality at the crossing. -/
theorem identity (pl : 0 < l) (lk : l < k) (ku : k < u) (pm : 0 < m) :
    weight l k u * (l/k * ((k+m)/(l+m))) + (1 - weight l k u)*((k+m)/(u+m))
      - floorScore l k u =
      (u-k)*(k-l)*(-k*l-k*m+l*m+l*u)^2 /
        (k*(u-l)*(l+m)*(m+u)*z l k u) := by
  have pk := pl.trans lk
  have pu := pk.trans ku
  have lu := sub_pos.mpr (lk.trans ku)
  have x := sub_pos.mpr lk
  have y := sub_pos.mpr ku
  have pz : 0 < z l k u := by unfold z; positivity
  unfold weight floorScore
  rw [add_comm m u]
  field_simp
  unfold z
  ring

theorem mixture (pl : 0 < l) (lk : l < k) (ku : k < u) (pm : 0 < m) :
    floorScore l k u * (2/(k+m)) ≤
      weight l k u * (l/k * (2/(l+m))) + (1-weight l k u) * (2/(u+m)) := by
  have pk := pl.trans lk
  have pu := pk.trans ku
  have lu := sub_pos.mpr (lk.trans ku)
  have x := sub_pos.mpr lk
  have y := sub_pos.mpr ku
  have pz : 0 < z l k u := by unfold z; positivity
  have h := identity pl lk ku pm
  have g := sub_nonneg.mp (h.ge.trans' (by positivity))
  have t := mul_le_mul_of_nonneg_right g (show 0 ≤ 2/(k+m) by positivity)
  have cancel (r : ℝ) : (k+m)/r * (2/(k+m)) = 2/r := by
    rw [div_mul_div_comm, mul_comm r, ← mul_div_mul_left (2:ℝ) r
      (show k+m ≠ 0 by positivity)]
  rw [add_mul, mul_assoc, mul_assoc (l/k), cancel, mul_assoc, cancel] at t
  exact t

theorem spacing (pl : 0 < l) (lk : l < k) (ku : k < u)
    (gu : 32*u ≤ 33*l) : 127/128 ≤ floorScore l k u := by
  have pk := pl.trans lk
  have lu := sub_pos.mpr (lk.trans ku)
  rw [floorScore, le_div_iff₀ (mul_pos pk lu)]
  unfold z
  nlinarith [sq_nonneg (2*k-l-u), mul_nonneg (show 0 ≤ k-32*(u-l) by linarith) lu.le]

variable [Fintype Ω]

def scores (r : Ω → I → ℝ) (m : Ω → ℝ) (d : ℝ) (i : I) :=
  ∑ j, r j i * (2/(d+m j))

def utility (r : Ω → I → ℝ) (m : Ω → ℝ) (a : Finset I) :=
  ∑ i ∈ a, scores r m a.card i

variable (r : Ω → I → ℝ) (M : Ω → ℝ) (pr : ∀ w i, 0 ≤ r w i) (pm : ∀ w, 0 < M w)
include pr pm

omit [DecidableEq I] in
theorem site_bound (pl : 0 < l) (lk : l < k) (ku : k < u) (i : I) :
    floorScore l k u * scores r M k i ≤
      weight l k u * (l/k * scores r M l i) + (1-weight l k u) * scores r M u i := by
  unfold scores
  simp_rw [mul_sum, ← sum_add_distrib]
  apply sum_le_sum
  intro j _
  simpa only [mul_add, mul_left_comm (r j i)] using
    mul_le_mul_of_nonneg_left (mixture pl lk ku (pm j)) (pr j i)

/-- The middle-length comparator is an arbitrary set, not necessarily
the best set of this size. No independence or lower bound on its score
is needed. -/
theorem bracket (a b c : Finset I)
    (pl : 0 < (b.card:ℝ)) (lk : (b.card:ℝ) < a.card) (ku : (a.card:ℝ) < c.card)
    (gu : 32*(c.card:ℝ) ≤ 33*(b.card:ℝ))
    (sub : b ⊆ a) (sup : a ⊆ c) (h : top (scores r M b.card) b a) :
    127/128 * utility r M a ≤ max (utility r M b) (utility r M c) := by
  have pk := pl.trans lk
  have pu := pk.trans ku
  have ps (d : ℝ) (pd : 0 < d) (i : I) : 0 ≤ scores r M d i :=
    sum_nonneg fun j _ => mul_nonneg (pr j i)
      (div_nonneg (by norm_num) (add_pos pd (pm j)).le)
  have small := fraction _ _ _ sub h
  have sm : (b.card:ℝ)/a.card * ∑ i ∈ a, scores r M b.card i ≤ utility r M b := by
    rw [div_mul_eq_mul_div, div_le_iff₀ pk, mul_comm (utility _ _ _)]
    exact small
  have lg : ∑ i ∈ a, scores r M c.card i ≤ utility r M c :=
    sum_le_sum_of_subset_of_nonneg sup (fun _ _ _ => ps _ pu _)
  have mid := sum_le_sum (s := a) (fun i _ => site_bound r M pr pm pl lk ku i)
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum, ← mul_sum] at mid
  obtain ⟨lo,hi⟩ := balance pl lk ku
  let x := max (utility r M b) (utility r M c)
  have bc : utility r M b ≤ x := le_max_left _ _
  have cc : utility r M c ≤ x := le_max_right _ _
  apply (mul_le_mul_of_nonneg_right (spacing pl lk ku gu)
    (show 0 ≤ utility r M a from sum_nonneg fun i _ => ps _ pk i)).trans
  apply mid.trans
  apply (add_le_add (mul_le_mul_of_nonneg_left (sm.trans bc) lo)
    (mul_le_mul_of_nonneg_left (lg.trans cc) (sub_nonneg.mpr hi))).trans
  change _ ≤ x
  exact le_of_eq (by ring)

omit pr pm [DecidableEq I] in
theorem stability (best left right chosen scoreL scoreR scoreC ε : ℝ)
    (unit : best ≤ 1) (gap : 127/128 * best ≤ max left right)
    (errL : left - scoreL ≤ 1/1089+ε) (errR : right - scoreR ≤ 1/1089+ε)
    (errC : scoreC - chosen ≤ 1/1089+ε)
    (winL : scoreL ≤ scoreC) (winR : scoreR ≤ scoreC) :
    best - chosen ≤ 1/128 + 2/1089 + 2*ε ∧ best - chosen < 1/100 + 2*ε := by
  rcases le_max_iff.mp gap with h | h <;> constructor <;> linarith

omit pr pm

def atSite (p : Ω → ℝ) (y : Ω → Finset I) (j : Ω) (i : I) :=
  if i ∈ y j then p j else 0

theorem overlap_utility (p : Ω → ℝ) (y : Ω → Finset I) (a : Finset I) :
    utility (atSite p y) (fun j => (y j).card) a =
      ∑ j, p j * (((a ∩ y j).card:ℝ) * (2/(a.card + ((y j).card:ℝ)))) := by
  unfold utility scores atSite
  rw [sum_comm]
  apply sum_congr rfl
  intro j _
  simp_rw [← sum_mul]
  rw [← sum_filter,filter_mem_eq_inter]
  simp
  ring

def advance (n a : ℕ) := min n (max (a+1) (33*a/32))

theorem safe_gap (n l k : ℕ) (lk : l < k) (ku : k < advance n l) :
    32*(advance n l:ℝ) ≤ 33*(l:ℝ) := by
  have h : l+1 ≤ 33*l/32 := by
    have t : l+1 < max (l+1) (33*l/32) :=
      lt_of_le_of_lt lk (ku.trans_le (min_le_right _ _))
    exact ((lt_max_iff.mp t).resolve_left (lt_irrefl _)).le
  suffices q : 32*advance n l ≤ 33*l by exact_mod_cast q
  have v : advance n l ≤ 33*l/32 := by
    rw [advance, max_eq_right h]
    exact min_le_right _ _
  calc
    _ ≤ 32*(33*l/32) := Nat.mul_le_mul_left 32 v
    _ = 33*l/32*32 := Nat.mul_comm _ _
    _ ≤ 33*l := Nat.div_mul_le_self _ _

theorem progress (n l : ℕ) (h : l < n) : l < advance n l ∧ advance n l ≤ n :=
  ⟨lt_min h (lt_max_of_lt_left (Nat.lt_succ_self _)),min_le_left _ _⟩

end EquiSymbol.VisualGrid
