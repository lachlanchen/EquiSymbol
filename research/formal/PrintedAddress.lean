import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
Each page site places one atom on a candidate print rectangle. All four
edges inherit the same probability masses. A threshold asks which side
of a cut the edge is on. The score sums proper binary scores over cuts.
-/

noncomputable section
namespace EquiSymbol.PrintedAddress
open Finset

variable {I K : Type} [Fintype I] [Fintype K]

def mean (p x : I → ℝ) := ∑ i, p i * x i

def variance (p x : I → ℝ) := mean p (fun i => (x i)^2) - (mean p x)^2

theorem square_about (p x : I → ℝ) (y : ℝ) (hp : ∑ i, p i = 1) :
    mean p (fun i => (x i-y)^2) = variance p x + (mean p x-y)^2 := by
  have h : ∀ i, p i * (x i - y)^2 =
      p i * (x i)^2 - (p i * x i) * (2*y) + p i * y^2 := by
    intro i
    ring
  unfold variance mean
  simp only [h, sum_add_distrib, sum_sub_distrib, ← sum_mul, hp]
  ring

theorem dispersion (p x : I → ℝ) (hp : ∑ i, p i = 1) :
    mean p (fun j => mean p (fun i => (x i - x j)^2)) = 2 * variance p x := by
  have h : ∀ j, p j * mean p (fun i => (x i - x j)^2) =
      p j * variance p x + p j * (x j - mean p x)^2 := by
    intro j
    rw [square_about _ _ _ hp]
    ring
  change (∑ j, p j * mean p (fun i => (x i - x j)^2)) = _
  simp only [h, sum_add_distrib]
  rw [← sum_mul, hp]
  change 1 * variance p x + mean p (fun j => (x j - mean p x)^2) = _
  rw [square_about _ _ _ hp]
  ring

/-- Energy score at a cut. No within-box or between-edge independence. -/
theorem energy (p x : I → ℝ) (y : ℝ) (hp : ∑ i, p i = 1) :
    (mean p x - y)^2 =
    mean p (fun i => (x i-y)^2) -
      mean p (fun j => mean p (fun i => (x i-x j)^2)) / 2 := by
  rw [square_about _ _ _ hp, dispersion _ _ hp]
  ring

def step (a t : ℝ) : ℝ := if a ≤ t then 1 else 0

theorem step_dist (x y t : ℝ) :
    (step x t - step y t)^2 = |step x t - step y t| := by
  unfold step
  split_ifs <;> norm_num

def cdf (p x : I → ℝ) (t : ℝ) := mean p (fun i => step (x i) t)

def Median (p x : I → ℝ) (m : ℝ) : Prop :=
  ∀ t, m ≤ t ↔ (1:ℝ)/2 ≤ cdf p x t

/-- A wrong side of any cut costs at least a quarter. -/
theorem median_mistake {p x : I → ℝ} {m : ℝ} (hm : Median p x m) (t y : ℝ) :
    |step m t - step y t| ≤ 4 * (cdf p x t - step y t)^2 := by
  have a := hm t
  unfold step
  by_cases h : m ≤ t
  · rw [if_pos h]
    by_cases hy : y ≤ t
    · rw [if_pos hy, sub_self, abs_zero]
      positivity
    rw [if_neg hy, sub_zero, abs_one, sub_zero]
    nlinarith [a.mp h, sq_nonneg (cdf p x t - 1 / 2)]
  rw [if_neg h]
  by_cases hy : y ≤ t
  · rw [if_pos hy, zero_sub, abs_neg, abs_one]
    have ht := lt_of_not_ge (mt a.mpr h)
    nlinarith [sq_nonneg (cdf p x t - 1/2)]
  rw [if_neg hy, sub_self, abs_zero]
  positivity

/-- A finite quadrature with breakpoints at every proposal and annotation.
    For hard boundaries the cut distance is the absolute edge displacement. -/
def distance (w t : K → ℝ) (x y : ℝ) :=
  ∑ k, w k * |step x (t k) - step y (t k)|

def score (w t : K → ℝ) (p x : I → ℝ) (y : ℝ) :=
  ∑ k, w k * (cdf p x (t k) - step y (t k))^2

theorem median_distance (w t : K → ℝ) {p x : I → ℝ} {m : ℝ}
    (hw : ∀ k, 0 ≤ w k) (hm : Median p x m) (y : ℝ) :
    distance w t m y ≤ 4 * score w t p x y := by
  unfold distance score
  rw [mul_sum]
  apply sum_le_sum
  intro k _
  calc
    _ ≤ w k * (4 * (cdf p x (t k) - step y (t k))^2) :=
      mul_le_mul_of_nonneg_left (median_mistake hm _ _) (hw k)
    _ = _ := by ring

theorem exchange (w : K → ℝ) (p : I → ℝ) (f : K → I → ℝ) :
    (∑ k, w k * mean p (f k)) = mean p (fun i => ∑ k, w k * f k i) := by
  unfold mean
  simp only [mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  apply sum_congr rfl
  intro k _
  ring

theorem score_identity (w t : K → ℝ) (p x : I → ℝ) (y : ℝ) (hp : ∑ i, p i = 1) :
    score w t p x y =
      mean p (fun i => distance w t (x i) y) -
      mean p (fun j => mean p (fun i => distance w t (x i) (x j))) / 2 := by
  unfold score cdf
  simp only [energy p _ _ hp, step_dist, mul_sub, ← mul_div_assoc, sum_sub_distrib,
    ← sum_div, exchange]
  rfl


def tail (w t : K → ℝ) (a : ℝ) := ∑ k, w k * step a (t k)

theorem distance_right (w t : K → ℝ) {a b : ℝ} (ha : a ≤ b) :
    distance w t a b = tail w t a - tail w t b := by
  unfold distance tail
  rw [← sum_sub_distrib]
  apply sum_congr rfl
  intro k _
  have h : step b (t k) ≤ step a (t k) := by
    unfold step
    split_ifs with h k'
    · exact le_rfl
    · exact absurd (ha.trans h) k'
    · exact zero_le_one
    · exact le_rfl
  rw [abs_of_nonneg (sub_nonneg.mpr h), mul_sub]

/-- When the cut weights are the widths to the next edge and the queried
    coordinates are breakpoints, their tail lengths suffice. -/
theorem distance_edge (w t : K → ℝ) {a b right : ℝ}
    (ha : tail w t a = right - a) (hb : tail w t b = right - b) :
    distance w t a b = |a-b| := by
  rcases le_total a b with h|h
  · rw [distance_right w t h, ha, hb, abs_of_nonpos (sub_nonpos.mpr h)]
    ring
  have sym : distance w t a b = distance w t b a := by
    unfold distance
    apply sum_congr rfl
    intro k _
    rw [abs_sub_comm]
  rw [sym, distance_right w t h, ha, hb, abs_of_nonneg (sub_nonneg.mpr h)]
  ring

theorem edge_median (w t : K → ℝ) {p x : I → ℝ} {m y right : ℝ}
    (hw : ∀ k, 0 ≤ w k) (hm : Median p x m)
    (h₁ : tail w t m = right - m) (h₂ : tail w t y = right - y) :
    |m-y| ≤ 4 * score w t p x y := by
  rw [← distance_edge w t h₁ h₂]
  exact median_distance w t hw hm y

/-- Ordered endpoints with the same atom weights yield ordered medians. -/
theorem coherent {p a b : I → ℝ} {m n : ℝ} (hn : ∀ i, 0 ≤ p i)
    (h : ∀ i, a i ≤ b i) (l : Median p a m) (r : Median p b n) :
    m ≤ n := by
  apply (l n).mpr
  apply ((r n).mp le_rfl).trans
  unfold cdf mean
  apply sum_le_sum
  intro i _
  apply mul_le_mul_of_nonneg_left _ (hn i)
  dsimp only [step]
  split_ifs with q s
  · exact le_rfl
  · exact absurd ((h i).trans q) s
  · exact zero_le_one
  · exact le_rfl

/-- Expected square loss is uniquely minimised at the conditional probability
    of crossing a cut. Global geometric consistency is a separate issue. -/
theorem proper (q z : ℝ) :
    q*(1-z)^2+(1-q)*z^2 = q*(1-q)+(z-q)^2 := by ring

theorem one_sided (p x : I → ℝ) :
    mean p (fun j => mean p (fun i => |x j-x i|)) / 2 =
    mean p (fun j => mean p (fun i => max (x j-x i) 0)) := by
  have h : ∀ i j, |x j-x i| = max (x j-x i) 0 + max (x i-x j) 0 := by
    intro i j
    rw [abs_eq_max_neg]
    rcases le_total (x i) (x j) with a|a
    · rw [max_eq_left (by linarith), max_eq_left (by linarith), max_eq_right (by linarith)]
      ring
    rw [max_eq_right (by linarith), max_eq_right (by linarith), max_eq_left (by linarith)]
    ring
  have swap :
      mean p (fun j => mean p (fun i => max (x i-x j) 0)) =
      mean p (fun j => mean p (fun i => max (x j-x i) 0)) := by
    unfold mean
    simp only [mul_sum]
    rw [sum_comm]
    apply sum_congr rfl
    intro i _
    apply sum_congr rfl
    intro j _
    ring
  unfold mean at *
  simp only [h, mul_add, sum_add_distrib, swap]
  ring


structure Line where
  l : ℝ
  r : ℝ
  ok : l ≤ r

namespace Line
def len (a : Line) := a.r-a.l
def between (a b : Line) := max a.r b.r - min a.l b.l
def both (a b : Line) := max 0 (min a.r b.r - max a.l b.l)
def err (a b : Line) := |a.l-b.l| + |a.r-b.r|

theorem size (a : Line) : 0 ≤ a.len := sub_nonneg.mpr a.ok

theorem sizes (a b : Line) :
    0 ≤ a.both b ∧ a.both b ≤ a.len ∧ a.both b ≤ b.len ∧
    a.len ≤ a.between b ∧ b.len ≤ a.between b := by
  refine ⟨le_max_left _ _, max_le (size a) ?_, max_le (size b) ?_, ?_, ?_⟩
  · exact sub_le_sub (min_le_left _ _) (le_max_left _ _)
  · exact sub_le_sub (min_le_right _ _) (le_max_right _ _)
  · exact sub_le_sub (le_max_left _ _) (min_le_left _ _)
  · exact sub_le_sub (le_max_right _ _) (min_le_right _ _)

theorem abs_length (x y : ℝ) : |x-y| = max x y - min x y := by
  rcases le_total x y with h|h
  · rw [max_eq_right h, min_eq_left h, abs_of_nonpos (sub_nonpos.mpr h)]
    ring
  rw [max_eq_left h, min_eq_right h, abs_of_nonneg (sub_nonneg.mpr h)]

theorem slack (a b : Line) :
    a.len + b.len - a.both b ≤ a.between b ∧
    a.between b - a.both b ≤ a.err b := by
  unfold len between both err
  have h := le_max_right (0:ℝ) (min a.r b.r - max a.l b.l)
  rw [abs_length, abs_length]
  constructor
  · linarith [min_add_max a.r b.r,min_add_max a.l b.l]
  linarith
end Line

def meet (a b c d : Line) := a.both b * c.both d
def area (a b c d : Line) := a.len*c.len + b.len*d.len - meet a b c d


theorem enclosure (a b c d : Line) :
    area a b c d ≤ a.between b * c.between d := by
  obtain ⟨_,ea,eb,_,_⟩ := a.sizes b
  obtain ⟨_,_,_,cq,dq⟩ := c.sizes d
  have nn := c.size.trans cq
  have splitting :=
    mul_le_mul_of_nonneg_left (c.slack d).1 a.size
  have part := mul_le_mul_of_nonneg_right ea (sub_nonneg.mpr (c.sizes d).2.2.1)
  have edge := mul_le_mul_of_nonneg_left dq (sub_nonneg.mpr eb)
  have full := mul_le_mul_of_nonneg_right (a.slack b).1 nn
  unfold area meet
  linarith

theorem included (a b c d : Line) : a.len*c.len ≤ area a b c d := by
  have ea := a.sizes b
  have eb := c.sizes d
  have h := mul_le_mul ea.2.2.1 eb.2.2.1 eb.1 b.size
  unfold area meet
  linarith

theorem fractions {u v x y : ℝ} (hp : 0 < u) (hq : 0 < v)
    (a : x ≤ u) (b : y ≤ v) :
    1 - x*y/(u*v) ≤ (u-x)/u + (v-y)/v := by
  have h := mul_nonneg (sub_nonneg.mpr a) (sub_nonneg.mpr b)
  field_simp
  apply div_le_div_of_nonneg_right _ (mul_nonneg hp.le hq.le)
  linarith

theorem axis_control (a b : Line) (ha : 0 < a.len) (q : ℝ) (h : a.err b ≤ q) :
    (a.between b-a.both b)/a.between b ≤ q/a.len := by
  have hb := (a.sizes b).2.2.2.1
  have hq : 0 ≤ q := (add_nonneg (abs_nonneg _) (abs_nonneg _)).trans h
  exact (div_le_div_of_nonneg_right ((a.slack b).2.trans h) (ha.trans_le hb).le).trans
    (div_le_div_of_nonneg_left hq ha hb)

/-- The annotated box is (a,c), the returned glyph box (b,d).
    Overlap loss is bounded by displacement relative to the target dimensions.
    The factor depends on the target, which can be arbitrarily narrow. -/
theorem rectangle_loss (a b c d : Line) (ha : 0 < a.len) (hc : 0 < c.len)
    (x y : ℝ) (hx : a.err b ≤ x) (hy : c.err d ≤ y) :
    1 - meet a b c d / area a b c d ≤ x/a.len + y/c.len := by
  obtain ⟨ea,el,_,ap,_⟩ := a.sizes b
  obtain ⟨eb,er,_,cq,_⟩ := c.sizes d
  have hu := (mul_pos ha hc).trans_le (included a b c d)
  calc
    _ ≤ 1 - meet a b c d/(a.between b*c.between d) := by
      apply sub_le_sub_left
      exact div_le_div_of_nonneg_left (mul_nonneg ea eb) hu (enclosure a b c d)
    _ ≤ _ := (fractions (ha.trans_le ap) (hc.trans_le cq)
        (el.trans ap) (er.trans cq)).trans
      (add_le_add (axis_control a b ha x hx) (axis_control c d hc y hy))


/-- The area bound for four marginal medians evaluated with cut scores.
    Distance identities require exact quadrature at the involved endpoints. -/
theorem price_of_a_cut (a b c d : Line) (ha : 0 < a.len) (hc : 0 < c.len)
    (w t : K → ℝ) (hw : ∀ k, 0 ≤ w k) (p xl xr yt yb : I → ℝ)
    (ml : Median p xl b.l) (mr : Median p xr b.r)
    (mt : Median p yt d.l) (mb : Median p yb d.r)
    (hl : distance w t b.l a.l = |b.l-a.l|)
    (hr : distance w t b.r a.r = |b.r-a.r|)
    (ht : distance w t d.l c.l = |d.l-c.l|)
    (hb : distance w t d.r c.r = |d.r-c.r|) :
    1 - meet a b c d / area a b c d ≤
      (4 * score w t p xl a.l + 4 * score w t p xr a.r)/a.len +
      (4 * score w t p yt c.l + 4 * score w t p yb c.r)/c.len := by
  apply rectangle_loss a b c d ha hc
  · unfold Line.err
    rw [abs_sub_comm a.l, abs_sub_comm a.r, ← hl, ← hr]
    exact add_le_add (median_distance w t hw ml _) (median_distance w t hw mr _)
  unfold Line.err
  rw [abs_sub_comm c.l, abs_sub_comm c.r, ← ht, ← hb]
  exact add_le_add (median_distance w t hw mt _) (median_distance w t hw mb _)

end EquiSymbol.PrintedAddress
