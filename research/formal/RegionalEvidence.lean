import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.Order
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
A visual answer is a union of cells cut from the original page. A cell has
foreground mass a and background mass b in the annotated picture. Cell sizes
need not agree and the foreground may be dependent across the whole picture.
All optima here concern this finite realised picture.
-/
noncomputable section
namespace EquiSymbol.RegionalEvidence

open Finset Real
variable {I : Type} [Fintype I]

def keep (pick : Bool) (x : ℝ) : ℝ := if pick then x else 0

def debt (x : ℝ) (pick : Bool) : ℝ := max x 0 - keep pick x

def choose (x : ℝ) : Bool := decide (0 ≤ x)

def hit (a : I → ℝ) (m : I → Bool) := ∑ i, keep (m i) (a i)

def cover (a b : I → ℝ) (m : I → Bool) := ∑ i, a i + hit b m

def overlap (a b : I → ℝ) (m : I → Bool) := hit a m / cover a b m

def offer (a b : I → ℝ) (q : ℝ) (i : I) := a i - q*b i

def bestAt (a b : I → ℝ) (q : ℝ) (i : I) := choose (offer a b q i)

def pressure (a b : I → ℝ) (q : ℝ) :=
  (∑ i, max (offer a b q i) 0) - q * ∑ i, a i

theorem debt_nonneg (x : ℝ) (k : Bool) : 0 ≤ debt x k := by
  cases k <;> simp [debt,keep]

theorem debt_self (x : ℝ) : debt x (choose x) = 0 := by
  by_cases hx : 0 ≤ x
  · simp [choose,debt,keep,hx,max_eq_left hx]
  · simp [choose,debt,keep,hx,max_eq_right (le_of_not_ge hx)]

theorem cover_pos {a b : I → ℝ} (total : 0 < ∑ i, a i)
    (hb : ∀ i, 0 ≤ b i) (m : I → Bool) : 0 < cover a b m := by
  apply add_pos_of_pos_of_nonneg total
  apply sum_nonneg
  intro i _
  cases m i <;> simp [keep,hb]

theorem hit_linear (a b : I → ℝ) (q : ℝ) (m : I → Bool) :
    hit (offer a b q) m = hit a m - q * hit b m := by
  unfold hit
  rw [mul_sum, ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  cases m i <;> simp [offer,keep]

theorem potential (a b : I → ℝ) (q : ℝ) (m : I → Bool) :
    (∑ i, debt (offer a b q i) (m i)) =
    pressure a b q + q * cover a b m - hit a m := by
  unfold debt
  rw [sum_sub_distrib]
  change _ - hit (offer a b q) m = _
  rw [hit_linear]
  unfold pressure cover
  ring

theorem threshold_value (a b : I → ℝ) (q : ℝ) :
    pressure a b q = hit a (bestAt a b q) - q * cover a b (bestAt a b q) := by
  have v := potential a b q (bestAt a b q)
  simp only [bestAt, debt_self, sum_const_zero] at v
  linarith

theorem optimum_iff {a b : I → ℝ} (total : 0 < ∑ i, a i)
    (hb : ∀ i, 0 ≤ b i) (q : ℝ) :
    pressure a b q = 0 ↔
    (∀ m, overlap a b m ≤ q) ∧ (∃ m, overlap a b m = q) := by
  constructor
  · intro h
    constructor
    · intro m
      have v := potential a b q m
      have nn : 0 ≤ ∑ i, debt (offer a b q i) (m i) := sum_nonneg fun _ _ => debt_nonneg _ _
      exact (div_le_iff₀ (cover_pos total hb m)).mpr (by linarith)
    · refine ⟨bestAt a b q, ?_⟩
      rw [overlap, div_eq_iff (cover_pos total hb _).ne']
      linarith [threshold_value a b q]
  · rintro ⟨upper, m, equal⟩
    have bound := (div_le_iff₀ (cover_pos total hb _)).mp (upper (bestAt a b q))
    have h := (div_eq_iff (cover_pos total hb _).ne').mp equal
    have nn : 0 ≤ ∑ i, debt (offer a b q i) (m i) := sum_nonneg fun _ _ => debt_nonneg _ _
    linarith [potential a b q m, threshold_value a b q]

theorem price_exists {a b : I → ℝ} (total : 0 < ∑ i, a i)
    (hb : ∀ i, 0 ≤ b i) : ∃ q, pressure a b q = 0 := by
  classical
  obtain ⟨m,_,best⟩ := exists_max_image univ (overlap a b) univ_nonempty
  exact ⟨_,(optimum_iff total hb _).mpr ⟨fun k => best k (mem_univ _),m,rfl⟩⟩

theorem price_unique {a b : I → ℝ} (total : 0 < ∑ i, a i)
    (hb : ∀ i, 0 ≤ b i) {q r : ℝ}
    (u : pressure a b q = 0) (v : pressure a b r = 0) : q = r := by
  obtain ⟨l,m,h⟩ := (optimum_iff total hb q).mp u
  obtain ⟨g,k,f⟩ := (optimum_iff total hb r).mp v
  exact le_antisymm (h ▸ g m) (f ▸ l k)

theorem regret {a b : I → ℝ} (total : 0 < ∑ i, a i)
    (hb : ∀ i, 0 ≤ b i) {q : ℝ} (best : pressure a b q = 0)
    (m : I → Bool) :
    (q - overlap a b m) * cover a b m = ∑ i, debt (offer a b q i) (m i) := by
  rw [potential, best, zero_add, overlap, sub_mul, div_mul_cancel₀ _ (cover_pos total hb m).ne']

theorem threshold_optimal {a b : I → ℝ} (total : 0 < ∑ i, a i)
    (hb : ∀ i, 0 ≤ b i) {q : ℝ} (best : pressure a b q = 0) :
    overlap a b (bestAt a b q) = q := by
  rw [overlap, div_eq_iff (cover_pos total hb _).ne']
  linarith [threshold_value a b q]

theorem foreground_cut {a b q : ℝ} (hmass : 0 < a+b) (hq : 0 ≤ q) :
    q*b ≤ a ↔ q/(1+q) ≤ a/(a+b) := by
  rw [div_le_iff₀ (by linarith : 0 < 1+q), div_mul_eq_mul_div, le_div_iff₀ hmass]
  constructor <;> intro h <;> linarith

/-! Bernoulli logarithmic loss also gives a quantitative certificate for the
excess cost of a hard decision. Natural-log units, with a zero target term
interpreted by continuity. -/

def part (p t : ℝ) := p * (log p - log t)
def divergence (p t : ℝ) := part p t + part (1-p) (1-t)
def binary (a b t : ℝ) := -(a * log t + b * log (1-t))

theorem log_root {p t : ℝ} (hp : 0 ≤ p) (ht : 0 < t) :
    (√p - √t)^2 ≤ part p t + (t-p) := by
  unfold part
  rcases hp.eq_or_lt with h | h
  · subst p
    simp [sq_sqrt ht.le]
  have hg := sqrt_pos.mpr h
  have ht' := sqrt_pos.mpr ht
  have u := mul_le_mul_of_nonneg_left
    (log_le_sub_one_of_pos (div_pos ht' hg)) hp
  rw [log_div ht'.ne' hg.ne', log_sqrt ht.le, log_sqrt hp, mul_sub] at u
  have factor : p * (√t / √p) = √p * √t := by
    rw [← mul_div_assoc, div_eq_iff hg.ne']
    calc
      _ = (√p)^2 * √t := by rw [sq_sqrt hp]
      _ = _ := by ring
  rw [mul_sub, factor] at u
  nlinarith only [u,sq_sqrt hp,sq_sqrt ht.le]

theorem two_roots (a b c d : ℝ) (left : a^2 + b^2 = 1) (right : c^2+d^2=1) :
    (a^2-c^2)^2 ≤ (a-c)^2 + (b-d)^2 := by
  have f : 2*(a^2-c^2) = (a-c)*(a+c)-(b-d)*(b+d) := by linarith
  have g : (a+c)^2+(b+d)^2 ≤ 4 := by
    nlinarith only [left,right,sq_nonneg (a-c),sq_nonneg (b-d)]
  have h := mul_le_mul_of_nonneg_left g
    (add_nonneg (sq_nonneg (a-c)) (sq_nonneg (b-d)))
  have lt : (2*(a^2-c^2))^2 ≤ ((a-c)^2+(b-d)^2) * ((a+c)^2+(b+d)^2) := by
    rw [f]
    nlinarith only [sq_nonneg ((a-c)*(b+d)+(b-d)*(a+c))]
  linarith

theorem binary_bound {p t : ℝ} (hp : 0 ≤ p) (hu : p ≤ 1)
    (ht : 0 < t) (hv : t < 1) : (p-t)^2 ≤ divergence p t := by
  have a := sub_nonneg.mpr hu
  have b := sub_pos.mpr hv
  have f := two_roots (√p) (√(1-p)) (√t) (√(1-t))
    (by rw [sq_sqrt hp,sq_sqrt a]; ring)
    (by rw [sq_sqrt ht.le,sq_sqrt b.le];ring)
  rw [sq_sqrt hp,sq_sqrt ht.le] at f
  unfold divergence
  linarith [log_root hp ht,log_root a b]

theorem balance_loss (a b t : ℝ) (pos : 0 < a+b) :
    binary a b t - binary a b (a/(a+b)) =
    (a+b) * divergence (a/(a+b)) t := by
  have ha : (a+b)*(a/(a+b))=a := mul_div_cancel₀ _ pos.ne'
  have hb : (a+b)*(1-a/(a+b))=b := by rw [mul_sub, mul_one, ha]; ring
  unfold divergence part binary
  rw [mul_add (a+b), ← mul_assoc (a+b), ha, ← mul_assoc (a+b), hb]
  ring

theorem calibrated_loss {a b t : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (pos : 0 < a+b) (ht : 0 < t) (hu : t < 1) :
    (a+b)*(a/(a+b)-t)^2 ≤ binary a b t - binary a b (a/(a+b)) := by
  rw [balance_loss _ _ _ pos]
  apply mul_le_mul_of_nonneg_left _ pos.le
  exact binary_bound (div_nonneg ha pos.le) ((div_le_one pos).mpr (by linarith)) ht hu

theorem wrong_side {p t : ℝ} :
    debt (2*p-1) (choose (2*t-1)) ≤ 2*|p-t| := by
  have l := le_abs_self (p-t)
  have r := neg_le_abs (p-t)
  unfold choose debt keep
  by_cases a : 0 ≤ 2*p-1 <;> by_cases b : 0 ≤ 2*t-1
  · simp [a,b,max_eq_left a]
  · simp [a,b,max_eq_left a]; linarith
  · simp [b,max_eq_right (le_of_not_ge a)]; linarith
  · simp [b,max_eq_right (le_of_not_ge a)]

theorem debt_scale (x z : ℝ) (k : Bool) (hz : 0 ≤ z) :
    debt (z*x) k = z * debt x k := by
  unfold debt
  have h : max (z*x) 0 = z * max x 0 := by
    rcases le_total 0 x with a | a
    · rw [max_eq_left a,max_eq_left (mul_nonneg hz a)]
    · rw [max_eq_right a, max_eq_right (mul_nonpos_of_nonneg_of_nonpos hz a), mul_zero]
  rw [h]
  cases k <;> simp [keep,mul_sub]

theorem site_bound {a b t : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (pos : 0 < a+b)
    (ht : 0 < t) (hu : t < 1) :
    (debt (a-b) (choose (2*t-1)))^2 ≤
      4*(a+b)*(binary a b t - binary a b (a/(a+b))) := by
  have identity : a-b = (a+b)*(2*(a/(a+b))-1) := by
    have h : (a+b)*(a/(a+b))=a := mul_div_cancel₀ _ pos.ne'
    linarith
  have v := wrong_side (p:=a/(a+b)) (t:=t)
  have square := mul_self_le_mul_self (debt_nonneg _ _) v
  rw [← sq, ← sq] at square
  rw [mul_pow,sq_abs] at square
  rw [identity,debt_scale _ _ _ pos.le,mul_pow]
  calc
    _ ≤ (a+b)^2*(2^2*(a/(a+b)-t)^2) := mul_le_mul_of_nonneg_left square (sq_nonneg _)
    _ = 4*(a+b)*((a+b)*(a/(a+b)-t)^2) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left (calibrated_loss ha hb pos ht hu) (by linarith)

def surplus (a b t : ℝ) := binary a b t - binary a b (a/(a+b))

theorem pile {u w z : I → ℝ}
    (hw : ∀ i, 0 < w i)
    (h : ∀ i, (u i)^2 ≤ 4 * w i * z i) :
    (∑ i, u i)^2 ≤ 4*(∑ i, w i)*(∑ i, z i) := by
  let d := fun i => u i / √(w i)
  have sqbound (i : I) : d i ^ 2 ≤ 4 * z i := by
    dsimp only [d]
    rw [div_pow, sq_sqrt (hw i).le, div_le_iff₀ (hw i)]
    linarith [h i]
  have unit : (∑ i, √(w i)*d i) = ∑ i, u i := by
    apply sum_congr rfl
    intro i _
    exact mul_div_cancel₀ _ (sqrt_pos.mpr (hw i)).ne'
  have rem : (∑ i, d i ^ 2) ≤ 4*∑ i, z i := by
    rw [mul_sum]
    exact sum_le_sum fun i _ => sqbound i
  have f := sum_mul_sq_le_sq_mul_sq univ (fun i => √(w i)) d
  have y : (∑ i, (√(w i))^2) = ∑ i, w i :=
    sum_congr rfl fun i _ => sq_sqrt (hw i).le
  rw [unit,y] at f
  calc
    _ ≤ _ := f
    _ ≤ (∑ i, w i) * (4 * ∑ i, z i) :=
      mul_le_mul_of_nonneg_left rem (sum_nonneg fun i _ => (hw i).le)
    _ = _ := by ring

/-- A small excess logarithmic loss on the tilted targets forces small
    realised Jaccard regret after a plain half threshold. The denominator
    is the actual union, so this certificate can be weak for small objects. -/
theorem overlap_certificate {a b t : I → ℝ} {q : ℝ}
    (total : 0 < ∑ i, a i) (ha : ∀ i, 0 ≤ a i) (hb : ∀ i, 0 ≤ b i)
    (hq : 0 < q) (mass : ∀ i, 0 < a i + q*b i)
    (best : pressure a b q = 0)
    (ht : ∀ i, 0 < t i) (hu : ∀ i, t i < 1) :
    let m := fun i => choose (2*t i-1)
    ((q - overlap a b m) * cover a b m)^2 ≤
      4*(∑ i, (a i + q*b i))*(∑ i, surplus (a i) (q*b i) (t i)) := by
  dsimp only
  rw [regret total hb best]
  apply pile mass
  intro i
  exact site_bound (ha i) (mul_nonneg hq.le (hb i)) (mass i) (ht i) (hu i)

/-- Recentring the visual measurements removes an arbitrary score
    shift common to all sites of one channel. -/
theorem lateral_offset (x w : I → ℝ) (c : ℝ) (i : I) (norm : ∑ j, w j = 1) :
    x i + c - (∑ j, w j * (x j + c)) = x i - (∑ j, w j * x j) := by
  simp only [mul_add, sum_add_distrib, ← sum_mul, norm, one_mul]
  ring

end EquiSymbol.RegionalEvidence
