import Mathlib.Data.Real.Basic
import Mathlib.Data.Real.Archimedean
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Integral reading of a line of print. The optical network predicts a mass
at each lattice site. Both the desired and predicted cumulative functions
may have flat segments. No independence model for the sites is assumed.
-/
noncomputable section
namespace EquiSymbol.GlyphMeasure
open Finset

/-- Length of intersection, allowing degenerate intervals. -/
def cut (a b x y : ℝ) := max 0 (min b y - max a x)

theorem symmetry (a b x y : ℝ) : cut a b x y = cut x y a b := by
  unfold cut
  rw [min_comm b y, max_comm a x]

theorem nonnegative (a b x y : ℝ) : 0 ≤ cut a b x y := le_max_left _ _

theorem rectangle {a b x y : ℝ} (h : a ≤ b) (g : x ≤ y) :
    cut a b x y = (min b y - min b x) - (min a y - min a x) := by
  unfold cut
  simp only [max_def, min_def]
  split_ifs <;> linarith

theorem rows (S : ℕ) (p : ℕ → ℝ)
    (inc : ∀ i < S, p i ≤ p (i+1))
    {a b : ℝ} (ha : p 0 ≤ a) (ab : a ≤ b) (hb : b ≤ p S) :
    (∑ i ∈ range S, cut (p i) (p (i+1)) a b) = b-a := by
  have eq : (∑ i ∈ range S, cut (p i) (p (i+1)) a b) =
      ∑ i ∈ range S, ((min (p (i+1)) b - min (p (i+1)) a)
                     - (min (p i) b - min (p i) a)) :=
    sum_congr rfl fun i hi => rectangle (inc i (mem_range.mp hi)) ab
  rw [eq, sum_range_sub (fun i => min (p i) b - min (p i) a),
      min_eq_right hb, min_eq_right (ab.trans hb),
      min_eq_left (ha.trans ab), min_eq_left ha]
  ring

theorem unit_row (S : ℕ) (p : ℕ → ℝ) (j : ℝ)
    (inc : ∀ i < S, p i ≤ p (i+1)) (hj : p 0 ≤ j) (hN : j+1 ≤ p S) :
    (∑ i ∈ range S, cut (p i) (p (i+1)) j (j+1)) = 1 := by
  rw [rows S p inc hj (by linarith) hN]
  ring

theorem column (N : ℕ) {a b : ℝ} (ha : 0 ≤ a) (ab : a ≤ b) (hb : b ≤ N) :
    (∑ j ∈ range N, cut a b j ((j:ℝ)+1)) = b-a := by
  have t := rows N (fun j => (j:ℝ)) (fun i _ => by simp)
    (a:=a) (b:=b) (by simpa) ab hb
  simpa only [Nat.cast_add, Nat.cast_one, symmetry a b] using t

theorem count {N : ℕ} {S : ℝ} (h : |S - (N:ℝ)| < 1/2) :
    ⌊S+1/2⌋₊ = N := by
  obtain ⟨l,u⟩ := abs_lt.mp h
  have : 0 ≤ (N:ℝ) := Nat.cast_nonneg N
  exact (Nat.floor_eq_iff (by linarith)).mpr ⟨by linarith,by linarith⟩

theorem order {a b x y c d z w : ℝ}
    (h : b ≤ c) (r : w ≤ x) (early : 0 < cut a b x y) :
    cut c d z w = 0 := by
  have t : max a x < min b y :=
    sub_pos.mp ((lt_max_iff.mp early).resolve_left (lt_irrefl _))
  have u := (le_max_right a x).trans_lt (t.trans_le (min_le_left b y))
  exact max_eq_left (sub_nonpos.mpr ((min_le_right d w).trans
    ((r.trans (u.le.trans h)).trans (le_max_left c z))))

/-- Rescaling the total perturbs a prefix by at most the total error. -/
theorem normalized {p a s n e t : ℝ}
    (pos : 0 < s) (hp : 0 ≤ p) (ps : p ≤ s)
    (localError : |p - a| ≤ e) (totalError : |s - n| ≤ t) :
    |p*n/s - a| ≤ e+t := by
  obtain ⟨l,r⟩ := abs_le.mp localError
  obtain ⟨v,w⟩ := abs_le.mp totalError
  have nn := (abs_nonneg _).trans totalError
  have z := mul_le_mul_of_nonneg_left ps nn
  apply abs_le.mpr
  constructor
  · rw [le_sub_iff_add_le, le_div_iff₀ pos]
    nlinarith [mul_le_mul_of_nonneg_right l pos.le, mul_le_mul_of_nonneg_right w hp]
  · rw [sub_le_iff_le_add, div_le_iff₀ pos]
    nlinarith [mul_le_mul_of_nonneg_right r pos.le, mul_le_mul_of_nonneg_right v hp]

theorem retained {p q j d : ℝ} (l : |p-j| ≤ d) (u : |q-(j+1)| ≤ d) :
    1-2*d ≤ cut p q j (j+1) := by
  have nn := (abs_nonneg _).trans l
  have left : max p j ≤ j+d := max_le (by linarith [(abs_le.mp l).2]) (by linarith)
  have right : j+1-d ≤ min q (j+1) := le_min (by linarith [(abs_le.mp u).1]) (by linarith)
  exact le_trans (by linarith : 1-2*d ≤ min q (j+1) - max p j) (le_max_right _ _)

/-- If the squared error over prefixes is small, every prefix is close. -/
theorem control (p : ℕ → ℝ) {i n : ℕ} {d : ℝ} (hi : i < n) (hd : 0 ≤ d)
    (h : (∑ k ∈ range n, p k ^ 2) ≤ d^2) : |p i| ≤ d := by
  have v := single_le_sum (f:=fun k => p k ^ 2) (fun k _ => sq_nonneg (p k))
    (mem_range.mpr hi)
  have z : p i ^ 2 ≤ d^2 := v.trans h
  by_contra! large
  have u := mul_pos (sub_pos.mpr large) (show 0 < |p i|+d by linarith)
  nlinarith [sq_abs (p i)]

/-- Uniform cumulative accuracy implies a bound on contamination
    for every glyph independently of the number of scan positions. -/
theorem overlap_guarantee {p q j s n d : ℝ}
    (pos : 0 < s) (lo : 0 ≤ p) (mid : p ≤ q) (hi : q ≤ s)
    (l : |p-j| ≤ d) (u : |q-(j+1)| ≤ d) (t : |s-n| ≤ d) :
    1-4*d ≤ cut (p*n/s) (q*n/s) j (j+1) := by
  have a := normalized pos lo (mid.trans hi) l t
  have b := normalized pos (lo.trans mid) hi u t
  linarith [retained a b]

/-- Retained mass guarantees a visual score advantage under a
    within-glyph margin and an upper bound on adverse contamination. -/
theorem decision {I : Type*} (S : Finset I) (w good gap : I → ℝ)
    (weight : ∀ i ∈ S, 0 ≤ w i) (unit : ∑ i ∈ S, w i = 1)
    {m l d : ℝ} (hm : 0 ≤ m+l)
    (scores : ∀ i ∈ S, (m+l)*good i - l ≤ gap i)
    (keep : 1-2*d ≤ ∑ i ∈ S, w i * good i)
    (strict : 2*d*(m+l) < m) : 0 < ∑ i ∈ S, w i * gap i := by
  have h : (m+l)*(∑ i ∈ S, w i * good i) - l*(∑ i ∈ S, w i)
      ≤ ∑ i ∈ S, w i * gap i := by
    rw [mul_sum, mul_sum, ← sum_sub_distrib]
    apply sum_le_sum
    intro i hi
    nlinarith [mul_le_mul_of_nonneg_left (scores i hi) (weight i hi)]
  rw [unit] at h
  nlinarith [mul_le_mul_of_nonneg_left keep hm]

end EquiSymbol.GlyphMeasure
