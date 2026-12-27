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

/-! The answer is a nonempty subset of the original locations.
These statements use no independence of the locations. -/
namespace EquiSymbol.VisualOverlap

def d (a x : ℝ) := (x-a)/(x+a)
def e (a x : ℝ) := 2 * Real.sqrt a / (x+a)

def remainder : List ℝ → ℝ → ℝ
  | [], _ => 1
  | a::l, x => d a x * remainder l x

def phi : List ℝ → ℝ → ℕ → ℝ
  | [], _, _ => 0
  | a::_, x, 0 => e a x
  | a::l, x, i+1 => d a x * phi l x i

def kernel (l : List ℝ) (x y : ℝ) :=
  ∑ i ∈ range l.length, phi l x i * phi l y i

theorem separate (a x y : ℝ) (ha : 0 < a) (hx : 0 < x) (hy : 0 < y) :
    e a x * e a y = (1 - d a x * d a y) * (2 / (x+y)) := by
  unfold e d
  rw [div_mul_div_comm, show 2 * Real.sqrt a * (2 * Real.sqrt a) = 4 * a by
    nlinarith [Real.sq_sqrt ha.le]]
  field_simp
  ring

theorem recurse (l : List ℝ) (a x y : ℝ) :
    kernel (a::l) x y = e a x * e a y + d a x * d a y * kernel l x y := by
  unfold kernel
  rw [List.length_cons, sum_range_succ', mul_sum, add_comm]
  simp only [phi]
  apply congrArg (e a x * e a y + ·)
  exact sum_congr rfl fun i _ => by ring

theorem factor (l : List ℝ) (x y : ℝ) (hx : 0 < x) (hy : 0 < y)
    (hp : ∀ a ∈ l, 0 < a) :
    kernel l x y = (1 - remainder l x * remainder l y) * (2 / (x+y)) := by
  induction l with
  | nil => simp [kernel, remainder]
  | cons a l ih =>
    have ha := hp a (by simp)
    rw [recurse, separate a x y ha hx hy, ih (fun b hb => hp b (List.mem_cons_of_mem _ hb))]
    simp only [remainder]
    ring

theorem contract (a x : ℝ) (ha : 0 < a) (hx : 0 < x) : |d a x| ≤ 1 := by
  have hp := add_pos hx ha
  unfold d
  rw [abs_div, abs_of_pos hp, div_le_iff₀ hp, one_mul, abs_le]
  constructor <;> linarith

/-- Two adjacent geometric scales suffice for the bound. -/
theorem bracket (a x : ℝ) (ha : 0 < a) (lo : a ≤ x) (hi : x ≤ 2*a) :
    |d (2*a) x| * |d a x| ≤ 1/33 := by
  have h₁ : 0 < x+a := by linarith
  have h₂ : 0 < x+2*a := by linarith
  unfold d
  rw [abs_div,abs_div,abs_of_pos h₂,abs_of_pos h₁,abs_of_nonpos (sub_nonpos.mpr hi),
      abs_of_nonneg (sub_nonneg.mpr lo),div_mul_div_comm]
  rw [div_le_iff₀ (mul_pos h₂ h₁)]
  nlinarith [sq_nonneg (17*x-24*a), sq_nonneg a]

def nodes : ℕ → List ℝ
  | 0 => [1]
  | n+1 => (2:ℝ)^(n+1) :: nodes n

theorem count (n : ℕ) : (nodes n).length = n+1 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [nodes, ih]

theorem nodal (n : ℕ) : ∀ a ∈ nodes n, 0 < a := by
  induction n with
  | zero => simp [nodes]
  | succ n ih =>
    intro a h
    rcases List.mem_cons.mp h with rfl|h
    · positivity
    · exact ih a h

theorem bounded (n : ℕ) (x : ℝ) (hx : 0 < x) :
    |remainder (nodes n) x| ≤ 1 := by
  induction n with
  | zero =>
    simpa [nodes,remainder] using contract 1 x (by norm_num) hx
  | succ n ih =>
    rw [nodes,remainder,abs_mul]
    exact (mul_le_of_le_one_left (abs_nonneg _) (contract _ _ (by positivity) hx)).trans ih

theorem envelope (n : ℕ) (x : ℝ) (lo : 1 ≤ x) (hi : x ≤ (2:ℝ)^(n+1)) :
    |remainder (nodes (n+1)) x| ≤ 1/33 := by
  have hx : 0 < x := by linarith
  induction n with
  | zero =>
    simpa [nodes,remainder,abs_mul] using bracket 1 x (by norm_num) lo (by simpa using hi)
  | succ n ih =>
    by_cases h : x ≤ (2:ℝ)^(n+1)
    · rw [nodes,remainder,abs_mul]
      exact (mul_le_of_le_one_left (abs_nonneg _) (contract _ _ (by positivity) hx)).trans (ih h)
    · have k := bracket (2^(n+1)) x (by positivity) (le_of_not_ge h)
        (by rw [pow_succ (2:ℝ) (n+1), mul_comm] at hi; exact hi)
      rw [nodes,nodes,remainder,remainder,abs_mul,abs_mul,
          ← mul_assoc, pow_succ (2:ℝ) (n+1),mul_comm ((2:ℝ)^(n+1)) 2]
      exact (mul_le_of_le_one_right (mul_nonneg (abs_nonneg _) (abs_nonneg _))
        (bounded n x hx)).trans k

/-- Relative error on the reciprocal term of the Dice score. -/
theorem dyadic (x y : ℝ) (lx : 1 ≤ x) (ly : 1 ≤ y)
    (hx : x ≤ 8192) (hy : y ≤ 8192) :
    |kernel (nodes 13) x y - 2/(x+y)| ≤ 1/1089 * (2/(x+y)) := by
  have px : 0 < x := by linarith
  have py : 0 < y := by linarith
  have a := envelope 12 x lx (by norm_num; exact hx)
  have b := envelope 12 y ly (by norm_num; exact hy)
  have pos : 0 < 2/(x+y) := by positivity
  rw [factor _ x y px py (nodal _),sub_mul,one_mul,sub_right_comm,sub_self,zero_sub,
      abs_neg,abs_mul,abs_mul,abs_of_pos pos]
  apply mul_le_mul_of_nonneg_right _ pos.le
  exact (mul_le_mul a b (abs_nonneg _) (by norm_num)).trans (by norm_num)

theorem norm (m : ℝ) (hm : 0 < m) : m * kernel (nodes 13) m m ≤ 1 := by
  rw [factor _ _ _ hm hm (nodal _), ← mul_assoc, mul_comm m _, mul_assoc,
    show m * (2 / (m + m)) = 1 by field_simp; ring, mul_one]
  nlinarith [sq_nonneg (remainder (nodes 13) m)]


variable {I Ω : Type} [DecidableEq I]

def location (a : Finset I) (i : I) (j : ℕ) : ℝ :=
  if i ∈ a then phi (nodes 13) a.card j else 0

def sites (a : Finset I) := a ×ˢ (range (nodes 13).length)

def pairing (a b : Finset I) :=
  ∑ z ∈ sites a, location a z.1 z.2 * location b z.1 z.2

theorem exact_pair (a b : Finset I) :
    pairing a b = ((a ∩ b).card : ℝ) * kernel (nodes 13) a.card b.card := by
  unfold pairing sites
  rw [sum_product]
  calc
    _ = ∑ i ∈ a, if i ∈ b then kernel (nodes 13) a.card b.card else 0 := by
      apply sum_congr rfl
      intro i hi
      by_cases h : i ∈ b <;> simp [location,hi,h,kernel]
    _ = _ := by
      rw [← sum_filter, show filter (· ∈ b) a = a ∩ b from by ext i; simp]
      simp

/-- The approximated response embedding has squared norm at most one. -/
theorem mask_energy (a : Finset I) (ha : 0 < (a.card : ℝ)) :
    (∑ z ∈ sites a, (location a z.1 z.2)^2) ≤ 1 := by
  have h := exact_pair a a
  rw [inter_self] at h
  simp only [sq]
  exact h.le.trans (norm _ ha)

/-- Absolute error even for a disjoint pair. The relative bound applies
only when the true overlap is positive. -/
def dice (a b : Finset I) := ((a ∩ b).card : ℝ) * (2/(a.card + (b.card : ℝ)))

theorem address_error (a b : Finset I) (la : 1 ≤ (a.card:ℝ)) (ha : (a.card:ℝ) ≤ 8192)
    (lb : 1 ≤ (b.card:ℝ)) (hb : (b.card:ℝ) ≤ 8192) :
    |pairing a b - dice a b| ≤ (1/1089)*dice a b := by
  rw [exact_pair]
  unfold dice
  rw [← mul_sub, abs_mul, abs_of_nonneg (Nat.cast_nonneg _),
      mul_left_comm (1/1089:ℝ)]
  apply mul_le_mul_of_nonneg_left (dyadic _ _ la lb ha hb) (Nat.cast_nonneg _)

theorem dice_unit (a b : Finset I) (la : 1 ≤ (a.card:ℝ)) (lb : 1 ≤ (b.card:ℝ)) :
    dice a b ≤ 1 := by
  have l : ((a ∩ b).card : ℝ) ≤ a.card := by
    exact_mod_cast card_le_card (show a ∩ b ⊆ a from inter_subset_left)
  have r : ((a ∩ b).card : ℝ) ≤ b.card := by
    exact_mod_cast card_le_card (show a ∩ b ⊆ b from inter_subset_right)
  have h : 0 < (a.card:ℝ) + b.card := by linarith
  unfold dice
  rw [← mul_div_assoc, div_le_iff₀ h]
  linarith

abbrev Field (I : Type) := I → ℕ → ℝ

def value (a : Finset I) (prediction : Field I) :=
  ∑ z ∈ sites a, location a z.1 z.2 * prediction z.1 z.2

theorem rank_each (a : Finset I) (prediction : Field I) :
    value a prediction =
      ∑ i ∈ a, ∑ j ∈ range (nodes 13).length, phi (nodes 13) a.card j * prediction i j := by
  unfold value sites
  rw [sum_product]
  exact sum_congr rfl fun i hi => by simp [location, hi]

/-- Error here is measured on the candidate support. An upper bound on the
whole field suffices simultaneously for every support. -/
theorem prediction_error (a : Finset I) (ha : 0 < (a.card:ℝ))
    (u v : Field I) (ε : ℝ) (ne : 0 ≤ ε)
    (bound : ∑ z ∈ sites a, (u z.1 z.2 - v z.1 z.2)^2 ≤ ε^2) :
    |value a u - value a v| ≤ ε := by
  have h := sum_mul_sq_le_sq_mul_sq (sites a)
    (fun z => location a z.1 z.2) (fun z => u z.1 z.2 - v z.1 z.2)
  have f := h.trans (mul_le_mul (mask_energy a ha) bound
    (sum_nonneg (fun _ _ => sq_nonneg _)) zero_le_one)
  unfold value
  rw [← sum_sub_distrib]
  simp_rw [← mul_sub]
  rw [one_mul] at f
  rw [abs_le]
  constructor <;> nlinarith

variable [Fintype Ω]

def fieldMean (p : Ω → ℝ) (Y : Ω → Finset I) : Field I :=
  fun i j => ∑ w, p w * location (Y w) i j

theorem expected_score (a : Finset I) (p : Ω → ℝ) (Y : Ω → Finset I) :
    value a (fieldMean p Y) = ∑ w, p w * pairing a (Y w) := by
  unfold value fieldMean pairing
  simp_rw [mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro w _
  exact sum_congr rfl fun i _ => by ring

def utility (p : Ω → ℝ) (Y : Ω → Finset I) (a : Finset I) := ∑ w, p w * dice a (Y w)

theorem statistical (a : Finset I) (p : Ω → ℝ) (Y : Ω → Finset I)
    (hp : ∀ w, 0 ≤ p w) (h : ∑ w, p w = 1)
    (la : 1 ≤ (a.card:ℝ)) (ha : (a.card:ℝ) ≤ 8192)
    (lb : ∀ w, 1 ≤ ((Y w).card:ℝ)) (hb : ∀ w, ((Y w).card:ℝ) ≤ 8192) :
    |value a (fieldMean p Y) - utility p Y a| ≤ 1/1089 := by
  rw [expected_score, utility, ← sum_sub_distrib]
  calc
    _ ≤ ∑ w, |p w * pairing a (Y w) - p w * dice a (Y w)| :=
      abs_sum_le_sum_abs _ _
    _ ≤ ∑ w, p w * (1/1089) := by
      apply sum_le_sum
      intro w _
      rw [← mul_sub, abs_mul, abs_of_nonneg (hp w)]
      apply mul_le_mul_of_nonneg_left _ (hp w)
      exact (address_error _ _ la ha (lb w) (hb w)).trans
        (mul_le_of_le_one_right (by norm_num) (dice_unit _ _ la (lb w)))
    _ = _ := by rw [← sum_mul,h,one_mul]

/-- Pointwise squared loss estimates the conditional mean of this field.
The excess risk is exactly squared distance to the mean. -/
theorem excess (p t : Ω → ℝ) (h : ∑ w, p w = 1) (prediction center : ℝ)
    (hm : ∑ w, p w * t w = center) :
    (∑ w, p w * (prediction - t w)^2) - (∑ w, p w * (center - t w)^2)
      = (prediction - center)^2 := by
  have lin (w : Ω) : p w * (prediction-t w)^2 - p w * (center-t w)^2 =
      p w * (prediction^2-center^2) - (p w*t w)*(2*(prediction-center)) := by ring
  rw [← sum_sub_distrib]
  simp_rw [lin, sum_sub_distrib, ← sum_mul, h, hm]
  ring

end EquiSymbol.VisualOverlap
