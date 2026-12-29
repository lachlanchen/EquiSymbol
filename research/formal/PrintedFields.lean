import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

/-!
Two pictures, one unknown word. A frame can be silent for two reasons.
Do not count a pair of silent runs in several interleavings.
-/
noncomputable section
namespace EquiSymbol.PrintedFields

inductive Move where
| left
| right
| joint

variable {C : Type*}

/-- On one CTC tape delete consecutive repetitions, then drop the blanks. -/
def pulses [DecidableEq C] (a : Option C) : List (Option C) → List (Option C)
| [] => []
| b :: t => (if b = a then none else b) :: pulses b t

def letters : List (Option C) → List C
| [] => []
| none :: t => letters t
| some c :: t => c :: letters t

/-- The bit is true once the first silent step to the right has been taken
    after a joint event. It prohibits silent left moves until the next event. -/
inductive Schedule : Bool → List (Option C) → List (Option C) → List Move → Prop
| done (b) : Schedule b [] [] []
| left {x y s} : Schedule false x y s → Schedule false (none::x) y (.left::s)
| right {x y s b} : Schedule true x y s → Schedule b x (none::y) (.right::s)
| joint {x y s b c} : Schedule false x y s →
    Schedule b (some c::x) (some c::y) (.joint::s)

theorem schedule_sound {b : Bool} {x y : List (Option C)} {s : List Move}
    (h : Schedule b x y s) : letters x = letters y := by
  induction h with
  | done => rfl
  | left _ ih => exact ih
  | right _ ih => exact ih
  | joint _ ih => simp [letters, ih]

theorem no_late_left {x y : List (Option C)} {s : List Move}
    (h : Schedule true (none::x) y s) : False := by
  induction y generalizing s with
  | nil => cases h
  | cons a t ih =>
    cases h with
    | right k => exact ih k

theorem unique_schedule {b : Bool} {x y : List (Option C)} {s t : List Move}
    (h : Schedule b x y s) (k : Schedule b x y t) : s = t := by
  induction h generalizing t with
  | done => cases k; rfl
  | left _ ih =>
    cases k with
    | left q => rw [ih q]
    | right q => exact (no_late_left q).elim
  | right h ih =>
    cases k with
    | left => exact (no_late_left h).elim
    | right q => rw [ih q]
  | joint _ ih =>
    cases k with
    | joint q => rw [ih q]

theorem schedule_complete (x y : List (Option C)) (h : letters x = letters y) :
    ∃ s, Schedule false x y s := by
  induction x generalizing y with
  | nil =>
    have p : ∀ b : Bool, ∃ s, Schedule b ([] : List (Option C)) y s := by
      induction y with
      | nil => exact fun b => ⟨_, Schedule.done b⟩
      | cons a t ih =>
        cases a with
        | none =>
          obtain ⟨s, hs⟩ := ih h true
          exact fun _ => ⟨_, Schedule.right hs⟩
        | some => simp [letters] at h
    exact p false
  | cons a x ih =>
    cases a with
    | none =>
      obtain ⟨s, hs⟩ := ih y h
      exact ⟨_, Schedule.left hs⟩
    | some c =>
      have p : ∀ b : Bool, ∃ s, Schedule b (some c::x) y s := by
        induction y with
        | nil => simp [letters] at h
        | cons a y prior =>
          cases a with
          | none =>
            obtain ⟨s, hs⟩ := prior h true
            exact fun _ => ⟨_, Schedule.right hs⟩
          | some d =>
            simp only [letters, List.cons.injEq] at h
            obtain ⟨rfl, ht⟩ := h
            obtain ⟨s, hs⟩ := ih y ht
            exact fun _ => ⟨_, Schedule.joint hs⟩
      exact p false

theorem one_alignment [DecidableEq C] (x y : List (Option C)) :
    letters (pulses none x) = letters (pulses none y) ↔
      ∃! s, Schedule false (pulses none x) (pulses none y) s := by
  constructor
  · intro h
    obtain ⟨s,hs⟩ := schedule_complete _ _ h
    exact ⟨s,hs,fun _ k => unique_schedule k hs⟩
  · rintro ⟨_,hs,_⟩
    exact schedule_sound hs

/-- Immediately after an event both frame labels equal its symbol. In its
    silent tail each side can keep the old label, or release it to blank. -/
theorem silent_transition [DecidableEq C] (old fresh : Option C) :
    (if fresh = old then none else fresh) = none ↔
      fresh = old ∨ fresh = none := by
  by_cases h : fresh = old <;> simp [h]

theorem matching_event [DecidableEq C] (x y : Option C) (d : C) :
    ((if some d = x then none else some d) = some d ∧
     (if some d = y then none else some d) = some d) ↔
     some d ≠ x ∧ some d ≠ y := by
  constructor
  · rintro ⟨r,s⟩
    exact ⟨fun h => by rw [if_pos h] at r; contradiction,
           fun h => by rw [if_pos h] at s; contradiction⟩
  · rintro ⟨h,g⟩
    rw [if_neg h,if_neg g]
    exact ⟨rfl,rfl⟩

open Finset
variable {X Y W : Type*}

def mass [DecidableEq W] (A : Finset X) (f : X → W) (p : X → ℝ) (w : W) :=
  ∑ i ∈ A, if f i = w then p i else 0

theorem pair_expansion [DecidableEq W] (A : Finset X) (B : Finset Y)
    (f : X → W) (g : Y → W) (p : X → ℝ) (q : Y → ℝ) (w : W) :
    mass A f p w * mass B g q w =
      ∑ i ∈ A, ∑ j ∈ B, if f i = w ∧ g j = w then p i * q j else 0 := by
  unfold mass
  rw [sum_mul]
  apply sum_congr rfl
  intro i _
  rw [mul_sum]
  apply sum_congr rfl
  intro j _
  by_cases hi : f i = w <;> by_cases hj : g j = w <;> simp [hi,hj]

/-- Summing over all path pairs counts precisely the dot product on
    collapsed strings, without the empty answer. -/
theorem collide [DecidableEq W] (A : Finset X) (B : Finset Y)
    (f : X → W) (g : Y → W) (p : X → ℝ) (q : Y → ℝ)
    (S : Finset W) (empty : W) (cover : ∀ i ∈ A, f i ∈ S ↔ f i ≠ empty) :
    (∑ w ∈ S, mass A f p w * mass B g q w) =
      ∑ i ∈ A, ∑ j ∈ B, if f i ≠ empty ∧ f i = g j then p i * q j else 0 := by
  simp_rw [pair_expansion]
  rw [sum_comm]
  apply sum_congr rfl
  intro i hi
  rw [sum_comm]
  apply sum_congr rfl
  intro j _
  by_cases h : f i = g j
  · simp_rw [← h, and_self]
    rw [sum_ite_eq]
    simp [cover i hi]
  · have n : ∀ w, ¬(f i = w ∧ g j = w) :=
      fun _ e => h (e.1.trans e.2.symm)
    simp [n, h]

theorem normalized_distance (S : Finset W) (p q : W → ℝ) (a b : ℝ)
    (ha : (∑ i ∈ S, (p i)^2) = a^2) (hb : (∑ i ∈ S, (q i)^2) = b^2) :
    (∑ i ∈ S, (b * p i - a * q i)^2) =
      2 * a * b * (a*b - ∑ i ∈ S, p i * q i) := by
  have scale : ∀ i, (b * p i - a * q i)^2 =
      b^2 * (p i)^2 + a^2 * (q i)^2 - (2*a*b) * (p i * q i) := by
    intro i
    ring
  simp_rw [scale]
  rw [sum_sub_distrib, sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum, ha,hb]
  ring

theorem normalized_le_one (S : Finset W) (p q : W → ℝ) (a b : ℝ)
    (ha : (∑ i ∈ S, (p i)^2) = a^2) (hb : (∑ i ∈ S, (q i)^2) = b^2)
    (h : 0 < a) (k : 0 < b) :
    (∑ i ∈ S, p i * q i) / (a*b) ≤ 1 := by
  have e : 0 ≤ ∑ i ∈ S, (b * p i - a * q i)^2 :=
    sum_nonneg (fun _ _ => sq_nonneg _)
  rw [normalized_distance S p q a b ha hb] at e
  have hab : 0 < 2*a*b := mul_pos (mul_pos (by norm_num) h) k
  exact (div_le_one (mul_pos h k)).mpr (sub_nonneg.mp (nonneg_of_mul_nonneg_right e hab))

/-- A one-letter alphabet. The most likely path reads two letters
    because the middle frame prefers a blank. Only one path reads two.
    The all-blank and the double-letter events leave a majority for one. -/
theorem strict_reversal :
    (42:ℝ)/100 < 58/100 ∧ (49:ℝ)/100 < 51/100 ∧
    (58:ℝ)/100 * (51/100) * (58/100) <
    1 - (42:ℝ)/100 * (51/100) * (42/100) - (58/100)*(51/100)*(58/100) := by
  norm_num

end EquiSymbol.PrintedFields
