import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.NormNum
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Spatial uncertainty belongs to the motor decision, even if the network
outputs just one glyph. A site is sampled as proxy truth; an action is
judged by a binary loss, not necessarily identity. Pixel geometry is
handled separately from this finite decision problem.
-/

open Finset
noncomputable section
namespace EquiSymbol.SurfaceDecision

variable {I A : Type}

def charge (bad : A → I → Bool) (w : I → ℝ) (a : A) (i : I) : ℝ :=
  if bad a i = true then w i else 0

def paid (bad : A → I → Bool) (w : I → ℝ) (a : A) (s : Finset I) : ℝ :=
  ∑ i ∈ s, charge bad w a i

theorem nonnegative (bad : A → I → Bool) {w : I → ℝ} (hw : ∀ i, 0 ≤ w i)
    (a : A) (i : I) : 0 ≤ charge bad w a i := by
  unfold charge
  split
  · exact hw i
  · exact le_rfl

theorem more (bad : A → I → Bool) {w : I → ℝ} (hw : ∀ i, 0 ≤ w i)
    (a : A) {s t : Finset I} (h : s ⊆ t) :
    paid bad w a s ≤ paid bad w a t := by
  exact sum_le_sum_of_subset_of_nonneg h (fun i _ _ => nonnegative bad hw a i)

variable [Fintype I]

def risk (bad : A → I → Bool) (w : I → ℝ) (a : A) := paid bad w a univ

def before (order : A → ℕ) (a b : A) (x y : ℝ) :=
  x < y ∨ (x = y ∧ order a ≤ order b)

theorem increasing {order : A → ℕ} {a b : A} {x y z : ℝ}
    (h : before order a b x y) (hy : y ≤ z) : before order a b x z := by
  rcases lt_or_eq_of_le hy with hy'|hy'
  · left
    exact lt_of_le_of_lt (h.elim le_of_lt (fun p => p.1.le)) hy'
  · rw [←hy']
    exact h

/-- One comparison with each truncated loss certifies a complete decision.
    The competitor-specific prefixes need not have the same length or order. -/
theorem certified (bad : A → I → Bool) {w : I → ℝ} (hw : ∀ i, 0 ≤ w i)
    (order : A → ℕ) (a : A) (seen : A → Finset I)
    (test : ∀ b, before order a b (risk bad w a) (paid bad w b (seen b))) :
    ∀ b, before order a b (risk bad w a) (risk bad w b) := by
  intro b
  exact increasing (test b) (more bad hw b (subset_univ _))

/-- With no other assumptions on unread losses the bound is attainable. -/
theorem attain [DecidableEq I] (bad : A → I → Bool) (w : I → ℝ)
    (s : Finset I) :
    ∃ ext : A → I → Bool, (∀ a, ∀ i ∈ s, ext a i = bad a i) ∧
      (∀ a, risk ext w a = paid bad w a s) := by
  refine ⟨fun a i => if i ∈ s then bad a i else false, ?_, ?_⟩
  · intro a i hi
    simp [hi]
  · intro a
    unfold risk paid
    rw [← Finset.sum_subset (subset_univ s) (f := fun i =>
        charge (fun a i => if i ∈ s then bad a i else false) w a i)
        (by intro i _ hi; simp [charge, hi])]
    apply Finset.sum_congr rfl
    intro i hi
    simp [charge, hi]

theorem mass_minus_credit (bad : A → I → Bool) (w : I → ℝ) (a : A) :
    risk bad w a = (∑ i, w i) - ∑ i, if bad a i = true then 0 else w i := by
  rw [← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  unfold charge
  split <;> simp

/-- Rounding down keeps a one-sided error. This saves a factor of two in regret. -/
theorem deficit (bad : A → I → Bool) (p q : I → ℝ) (le : ∀ i, q i ≤ p i)
    (a : A) : risk bad q a ≤ risk bad p a ∧
    risk bad p a ≤ risk bad q a + ∑ i, (p i - q i) := by
  unfold risk paid
  constructor
  · apply sum_le_sum
    intro i _
    unfold charge
    split
    · exact le i
    · exact le_rfl
  · rw [← sum_add_distrib]
    apply sum_le_sum
    intro i _
    unfold charge
    split <;> linarith [le i]

theorem transfer (source target : A → I → Bool) (p : I → ℝ) (hp : ∀ i, 0 ≤ p i)
    (D : I → Bool)
    (h : ∀ i, D i = false → ∀ a, source a i = target a i) (a : A) :
    risk source p a ≤ risk target p a + ∑ i, if D i then p i else 0 := by
  unfold risk paid
  rw [← sum_add_distrib]
  apply sum_le_sum
  intro i _
  cases e : D i with
  | false => simp [charge, h i e]
  | true =>
    have hb := nonnegative target hp a i
    have ha : charge source p a i ≤ p i := by
      unfold charge
      split
      · exact le_rfl
      · exact hp i
    simp only [↓reduceIte]
    exact le_add_of_nonneg_of_le hb ha

/-- A proxy need not coincide with the true polygon. Only changes of
    the available actions' pass/fail decisions incur the second charge. -/
theorem proxy_regret (real proxy : A → I → Bool) (p q : I → ℝ)
    (hp : ∀ i, 0 ≤ p i) (le : ∀ i, q i ≤ p i) (D : I → Bool)
    (h : ∀ i, D i = false → ∀ a, real a i = proxy a i)
    (a : A) (opt : ∀ b, risk proxy q a ≤ risk proxy q b) (b : A) :
    risk real p a - risk real p b ≤
    (∑ i, (p i - q i)) + 2 * ∑ i, if D i then p i else 0 := by
  have back : ∀ i, D i = false → ∀ c, proxy c i = real c i :=
    fun i hi c => (h i hi c).symm
  linarith only [(deficit proxy p q le a).2, (deficit proxy p q le b).1,
    transfer real proxy p hp D h a, transfer proxy real p hp D back b, opt b]

/- Area identities for two axis-aligned rectangles. x and y denote the
   signed lengths of the intersections of the two projections, and w,W,h,H
   the four positive side lengths. Hitting is possible only for x,y > 0. -/

def twiceHull (w W h H x y : ℝ) :=
  (w+W-x)*(h+H) + (h+H-y)*(w+W) - w*H - W*h

def corners (a b c d : ℝ) :=
  max 0 (-(a*c)) + max 0 (a*d) + max 0 (b*c) + max 0 (-(b*d))

theorem span (l r L R : ℝ) :
    max r R - min l L = (r-l)+(R-L)-(min r R - max l L) := by
  rcases le_total r R with u|u <;> rcases le_total l L with v|v <;>
    simp [max_eq_left, max_eq_right, min_eq_left, min_eq_right, u, v] <;> ring

theorem deltas (l r L R : ℝ) :
    |l-L| + |r-R| = (r-l)+(R-L)-2*(min r R-max l L) := by
  rcases le_total r R with u|u <;> rcases le_total l L with v|v <;>
    simp [max_eq_left, max_eq_right, min_eq_left, min_eq_right, u, v,
      abs_of_nonpos, abs_of_nonneg, sub_nonpos, sub_nonneg] <;> ring

theorem clip (z : ℝ) : 2 * max 0 z = |z| + z := by
  rcases le_total 0 z with h|h
  · rw [max_eq_right h, abs_of_nonneg h]; ring
  · rw [max_eq_left h, abs_of_nonpos h]; ring

theorem cut (a b c d : ℝ) :
    2 * corners a b c d =
      (|a| + |b|) * (|c| + |d|) - (b-a)*(d-c) := by
  unfold corners
  simp only [mul_add, clip, abs_neg, abs_mul]
  ring

/-- Compute the hull as the enclosing rectangle less the missing corner
    triangles, or from spans alone. Both give the same integer test. -/
theorem area (l r L R t u T U : ℝ) :
    2 * (max r R - min l L) * (max u U - min t T)
       - corners (l-L) (r-R) (t-T) (u-U) =
    twiceHull (r-l) (R-L) (u-t) (U-T) (min r R-max l L) (min u U-max t T) := by
  have h := cut (l-L) (r-R) (t-T) (u-U)
  rw [deltas l r L R, deltas t u T U] at h
  rw [span l r L R, span t u T U]
  unfold twiceHull
  linarith only [h]

theorem extra (w W h H x y : ℝ) :
    twiceHull w W h H x y =
      2 * (w*h + W*H - x*y) + (w-x)*(H-y) + (W-x)*(h-y) := by
  unfold twiceHull
  ring

theorem symmetric (w W h H x y : ℝ) :
    twiceHull w W h H x y = twiceHull h H w W y x := by
  unfold twiceHull
  ring

theorem project {w W h H x y : ℝ} (x0 : 0 < x) (y0 : 0 < y)
    (wx : x ≤ w) (Wx : x ≤ W) (hy : y ≤ h) (Hy : y ≤ H)
    (hit : twiceHull w W h H x y ≤ 4*x*y) :
    w+W ≤ 3*x := by
  have lo : (w+W-x)*y ≤ w*h + W*H - x*y := by
    nlinarith [mul_le_mul_of_nonneg_left hy (x0.le.trans wx),
      mul_le_mul_of_nonneg_left Hy (x0.le.trans Wx)]
  rw [extra] at hit
  have h1 := mul_nonneg (sub_nonneg.mpr wx) (sub_nonneg.mpr Hy)
  have h2 := mul_nonneg (sub_nonneg.mpr Wx) (sub_nonneg.mpr hy)
  apply le_of_mul_le_mul_right _ y0
  linarith only [h1, h2, lo, hit]

/-- A cheap rejection before an area test. -/
theorem two_axes {w W h H x y : ℝ} (x0 : 0 < x) (y0 : 0 < y)
    (wx : x ≤ w) (Wx : x ≤ W) (hy : y ≤ h) (Hy : y ≤ H)
    (hit : twiceHull w W h H x y ≤ 4*x*y) :
    w+W ≤ 3*x ∧ h+H ≤ 3*y := by
  constructor
  · exact project x0 y0 wx Wx hy Hy hit
  · rw [symmetric] at hit
    rw [mul_assoc, mul_comm x y, ←mul_assoc] at hit
    exact project y0 x0 hy Hy wx Wx hit

/-- The projection bound is tight without information on the other axis. -/
theorem equal_heights {h : ℝ} (hh : 0 < h) (w W x : ℝ) :
    twiceHull w W h h x h ≤ 4*x*h ↔ w+W ≤ 3*x := by
  unfold twiceHull
  constructor
  · intro p
    apply le_of_mul_le_mul_right _ hh
    linarith only [p]
  · intro q
    linarith only [mul_le_mul_of_nonneg_right q hh.le]

/-- A hit must put the doubled target centre between the doubled action
    endpoints. This also applies with target and action exchanged. -/
theorem centre {l r L R : ℝ}
    (h : (r-l)+(R-L) ≤ 3 * (min r R - max l L)) :
    2*l ≤ L+R ∧ L+R ≤ 2*r := by
  have a := min_le_left r R
  have b := min_le_right r R
  have c := le_max_left l L
  have d := le_max_right l L
  constructor <;> linarith

/-- Exact worst-case approximation factor in additive units for selecting a
    single most probable latent site. Compare to ANY other action. -/
theorem modal_regret [DecidableEq I] (bad : I → I → Bool) (w : I → ℝ)
    (hw : ∀ i, 0 ≤ w i) (a b : I) (ab : a ≠ b) (mode : ∀ i, w i ≤ w a)
    (self : bad a a = false) (sym : bad a b = bad b a) :
    ((Fintype.card I : ℝ)-1)*(risk bad w a-risk bad w b) ≤
      ((Fintype.card I : ℝ)-2) * ∑ i, w i := by
  let s := (univ.erase a).erase b
  have ha : a ∈ (univ : Finset I) := mem_univ a
  have hb : b ∈ univ.erase a := mem_erase.mpr ⟨ab.symm,mem_univ b⟩
  have split_sum (f : I → ℝ) : ∑ i, f i = (∑ i ∈ s, f i) + f b + f a := by
    dsimp only [s]
    rw [sum_erase_add _ _ hb, sum_erase_add _ _ ha]
  have cnt : (Fintype.card I : ℝ) = s.card + 1 + (1 : ℝ) := by
    have hl : s.card + 1 + 1 = Fintype.card I := by
      dsimp only [s]
      rw [card_erase_add_one hb, card_erase_add_one ha, card_univ]
    exact_mod_cast hl.symm
  have hsmall : (∑ i ∈ s, w i) ≤ (s.card : ℝ) * w a := by
    simpa using (sum_le_sum (s := s) (g := fun _ => w a) (fun i _ => mode i))
  have h_a : risk bad w a ≤ (∑ i, w i) - w a := by
    unfold risk paid
    rw [split_sum,split_sum w]
    have aux : ∀ i, charge bad w a i ≤ w i := by
      intro i
      unfold charge
      split
      · exact le_rfl
      · exact hw i
    have hh : charge bad w a a = 0 := by simp [charge,self]
    linarith [sum_le_sum (s := s) (fun i _ => aux i), aux b]
  have hb0 : 0 ≤ risk bad w b := sum_nonneg fun i _ => nonnegative bad hw b i
  have hrest : risk bad w a - risk bad w b ≤ (s.card : ℝ) * w a := by
    have diff : charge bad w a b - charge bad w b a ≤ 0 := by
      cases h : bad b a
      · simp [charge,sym,h]
      · simpa [charge,sym,h] using mode b
    have upper : ∀ i, charge bad w a i ≤ w i := by
      intro i
      unfold charge
      split
      · exact le_rfl
      · exact hw i
    have hh : charge bad w a a = 0 := by simp [charge,self]
    have rest : 0 ≤ ∑ i ∈ s, charge bad w b i :=
      sum_nonneg fun i _ => nonnegative bad hw b i
    unfold risk paid
    rw [split_sum,split_sum (charge bad w b)]
    linarith [nonnegative bad hw b b, sum_le_sum (s := s) (fun i _ => upper i)]
  rw [cnt]
  have hs : (0 : ℝ) ≤ s.card := Nat.cast_nonneg _
  linarith only [hrest, mul_le_mul_of_nonneg_left (sub_le_iff_le_add.mpr
    (h_a.trans (le_add_of_nonneg_right hb0))) hs]

/- n = m+2 sites, unit-height rectangles of width four. Their left edges
   lie at 0, 1, 2, ..., 2. The first and all the last sites have unit
   mass. Only the intermediary, at 1, has zero weight. -/
def offset {m : ℕ} (i : Fin (m+2)) : ℝ :=
  Fin.cases 0 (Fin.cases 1 (fun _ => 2)) i

def unitVote {m : ℕ} (i : Fin (m+2)) : ℝ :=
  Fin.cases 1 (Fin.cases 0 (fun _ => 1)) i

def lost {m : ℕ} (a i : Fin (m+2)) : Bool := by
  classical
  exact decide (4*(4-|offset a-offset i|) <
    twiceHull 4 4 1 1 (4-|offset a-offset i|) 1)

theorem tight (m : ℕ) :
    let a := (0 : Fin (m+2))
    let b := Fin.succ (0 : Fin (m+1))
    (∀ i : Fin (m+2), 0 ≤ unitVote i ∧ unitVote i ≤ unitVote a) ∧
    risk lost unitVote a = m ∧ risk lost unitVote b = 0 ∧
    ∑ i : Fin (m+2), unitVote i = (m : ℝ) + 1 := by
  dsimp only
  constructor
  · intro i
    refine Fin.cases ?_ (fun j => ?_) i
    · norm_num [unitVote]
    · refine Fin.cases ?_ (fun k => ?_) j <;>
        simp only [unitVote, Fin.cases_zero, Fin.cases_succ] <;> norm_num
  · unfold risk paid
    rw [Fin.sum_univ_succ,Fin.sum_univ_succ,Fin.sum_univ_succ,Fin.sum_univ_succ,
        Fin.sum_univ_succ,Fin.sum_univ_succ]
    simp only [charge,lost,unitVote,offset,Fin.cases_zero,Fin.cases_succ]
    norm_num [twiceHull,abs_of_nonpos]
    ring

end EquiSymbol.SurfaceDecision
