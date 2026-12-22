import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Four independent candidates drawn from arbitrary positive weights.
The dimension is not fixed. Interval endpoints are unnormalised masses.
Known rankings may be weak. The theorems quantify over every remaining
amount of weight placed in, below and above two compared rank classes.
-/
noncomputable section
open Finset
namespace EquiSymbol.VisualCompetition

def H (a b : ℝ) : ℝ := (a+b)*(a^2+b^2)
def value (w a b : ℝ) : ℝ := w * H a b
def ceiling (w t : ℝ) : ℝ := t^4 - (t-w)^4

theorem telescoping (a b : ℝ) :
    value (b-a) a b = b^4 - a^4 := by
  unfold value H
  ring

theorem first_at_top (w a b : ℝ) :
    value w a b = w*b^3 + a*w*b^2 + a^2*w*b + a^3*w := by
  unfold value H
  ring

theorem group_weight {ι : Type} (S : Finset ι) (w : ι → ℝ) (a b : ℝ)
    (mass : (∑ i ∈ S, w i) = b - a) :
    (∑ i ∈ S, value (w i) a b) = b^4-a^4 := by
  unfold value
  rw [← sum_mul, mass]
  exact telescoping a b

theorem conservation (a : ℕ → ℝ) (n : ℕ) :
    (∑ i ∈ range n, value (a (i+1)-a i) (a i) (a (i+1))) =
      (a n)^4 - (a 0)^4 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ,ih,telescoping]
    ring

theorem H_pos {a b : ℝ} (ha : 0 ≤ a) (hb : 0 < b) : 0 < H a b := by
  exact mul_pos (add_pos_of_nonneg_of_pos ha hb)
    (add_pos_of_nonneg_of_pos (sq_nonneg a) (pow_pos hb _))

theorem H_mono {a b c d : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hac : a ≤ c) (hbd : b ≤ d) : H a b ≤ H c d := by
  exact mul_le_mul (add_le_add hac hbd)
    (add_le_add (pow_le_pow_left ha hac 2) (pow_le_pow_left hb hbd 2))
    (add_nonneg (sq_nonneg a) (sq_nonneg b))
    (add_nonneg (ha.trans hac) (hb.trans hbd))

theorem monotone {w a b c d : ℝ} (hw : 0 ≤ w) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hac : a ≤ c) (hbd : b ≤ d) : value w a b ≤ value w c d :=
  mul_le_mul_of_nonneg_left (H_mono ha hb hac hbd) hw

theorem scale (w a b z : ℝ) : value w (a*z) (b*z) = value w a b * z^3 := by
  unfold value H
  ring

theorem floor_bound {w a b : ℝ} (hw : 0 ≤ w) (ha : 0 ≤ a) (hwab : w ≤ b-a) :
    w^4 ≤ value w a b := by
  have lb := monotone (a:=0) (b:=w) hw le_rfl hw ha (show w ≤ b by linarith)
  convert lb using 1
  unfold value H
  ring

theorem peak_bound {w a b t : ℝ} (hw : 0 ≤ w) (ha : 0 ≤ a)
    (hwab : w ≤ b-a) (hbt : b ≤ t) : value w a b ≤ ceiling w t := by
  have hb : 0 ≤ b := by linarith
  refine (monotone hw ha hb (show a ≤ t-w by linarith) hbt).trans ?_
  unfold ceiling value H
  exact le_of_eq (by ring)

theorem envelope_sharp (w t : ℝ) :
    value w 0 w = w^4 ∧ value w (t-w) t = ceiling w t := by
  unfold ceiling value H
  constructor <;> ring

/-- With both ranks still hidden, the lightest possible mass of one and
largest possible mass of the other are attained together at opposite ends. -/
theorem unseen_iff {p q t : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (h : p+q ≤ t) :
    (∀ a b c d : ℝ, 0 ≤ a → p ≤ b-a → b ≤ t →
      0 ≤ c → q ≤ d-c → d ≤ t → value q c d < value p a b) ↔
       ceiling q t < p^4 := by
  constructor
  · intro all
    have k := all 0 p (t-q) t le_rfl (by linarith) (by linarith)
      (by linarith) (by linarith) le_rfl
    rwa [(envelope_sharp p t).1,(envelope_sharp q t).2] at k
  · intro ok a b c d ha hp' _ hc hq' hd
    exact lt_of_le_of_lt (peak_bound hq hc hq' hd) (ok.trans_le (floor_bound hp ha hp'))

/-- Adding the same amount of lower-ranked mass changes a lower site's
multiplier by at least as large a factor as it changes a higher site's. -/
theorem lever {a u x r : ℝ} (low : a ≤ u) (rest : x ≤ r) :
    (a+x)*(u+r) ≤ (a+r)*(u+x) := by
  nlinarith only [mul_nonneg (sub_nonneg.mpr low) (sub_nonneg.mpr rest)]

theorem lower_growth {p a b u x r : ℝ}
    (hp : 0 ≤ p) (ha : 0 ≤ a) (ab : a ≤ b) (bu : b ≤ u)
    (hx : 0 ≤ x) (xr : x ≤ r) :
    value p (a+x) (b+x) * (u+r)^3 ≤ value p (a+r) (b+r) * (u+x)^3 := by
  rw [← scale, ← scale]
  exact monotone hp (mul_nonneg (add_nonneg ha hx)
      (add_nonneg ((ha.trans ab).trans bu) (hx.trans xr)))
    (mul_nonneg (add_nonneg (ha.trans ab) hx)
      (add_nonneg ((ha.trans ab).trans bu) (hx.trans xr)))
    (lever (ab.trans bu) xr) (lever bu xr)

theorem upper_growth {q u c d x r : ℝ}
    (hq : 0 ≤ q) (hu : 0 ≤ u) (uc : u ≤ c) (cd : c ≤ d)
    (hx : 0 ≤ x) (xr : x ≤ r) :
    value q (c+r) (d+r) * (u+x)^3 ≤ value q (c+x) (d+x) * (u+r)^3 := by
  rw [← scale, ← scale]
  have lo := lever uc xr
  have hi := lever (uc.trans cd) xr
  rw [mul_comm (u+x),mul_comm (u+r)] at lo hi
  exact monotone hq (mul_nonneg (add_nonneg (hu.trans uc) (hx.trans xr))
      (add_nonneg hu hx))
    (mul_nonneg (add_nonneg (hu.trans (uc.trans cd)) (hx.trans xr))
      (add_nonneg hu hx)) lo hi

/-- Exact certification of the higher-scored read candidate. The unread
mass can tie either class. The worst completion puts it all below both. -/
theorem higher_iff {p q a b c d r : ℝ}
    (hp : 0 ≤ p) (hq : 0 ≤ q) (ha : 0 ≤ a) (ab : a ≤ b) (hb : 0 < b)
    (bc : b ≤ c) (cd : c ≤ d) (hr : 0 ≤ r) :
    (∀ x y u v : ℝ, 0 ≤ x → x ≤ y → y ≤ u → u ≤ v → v ≤ r →
      value p (a+x) (b+y) < value q (c+u) (d+v)) ↔
      value p (a+r) (b+r) < value q (c+r) (d+r) := by
  constructor
  · intro h
    exact h r r r r hr le_rfl le_rfl le_rfl le_rfl
  · intro h x y u v hx xy yu uv vr
    have hy := hx.trans xy
    have yr := (yu.trans uv).trans vr
    have left := lower_growth hp ha ab le_rfl hy yr
    have right := upper_growth hq hb.le bc cd hy yr
    have mid := mul_lt_mul_of_pos_right h (pow_pos (add_pos_of_pos_of_nonneg hb hy) 3)
    have step := (lt_of_le_of_lt left mid).trans_le right
    have g := lt_of_mul_lt_mul_right step (pow_pos (add_pos_of_pos_of_nonneg hb hr) 3).le
    have lo := monotone hp (add_nonneg ha hx) (add_nonneg hb.le hy)
      (add_le_add_left xy a) (le_refl (b+y))
    have hi := monotone hq (add_nonneg (hb.le.trans bc) hy)
      (add_nonneg (hb.le.trans (bc.trans cd)) hy)
      (add_le_add_left yu c) (add_le_add_left (yu.trans uv) d)
    exact (lt_of_le_of_lt lo g).trans_le hi

/-- The alternate extremal completion places all the unread mass
strictly between the two ranks. -/
theorem lower_iff {p q a b c d r : ℝ}
    (hp : 0 ≤ p) (hq : 0 ≤ q) (ha : 0 ≤ a) (ab : a ≤ b)
    (bc : b ≤ c) (cd : c ≤ d) (hr : 0 ≤ r) :
    (∀ x y u v : ℝ, 0 ≤ x → x ≤ y → y ≤ u → u ≤ v → v ≤ r →
      value q (c+u) (d+v) < value p (a+x) (b+y)) ↔
      value q (c+r) (d+r) < value p a b := by
  constructor
  · intro h
    simpa using h 0 0 r r le_rfl le_rfl hr le_rfl le_rfl
  · intro h x y u v hx xy yu uv vr
    have hu := (hx.trans xy).trans yu
    have hc := ha.trans (ab.trans bc)
    have lo := monotone hp ha (ha.trans ab)
      (le_add_of_nonneg_right hx) (le_add_of_nonneg_right (hx.trans xy))
    have hi := monotone hq (add_nonneg hc hu)
      (add_nonneg (hc.trans cd) (hu.trans uv))
      (add_le_add_left (uv.trans vr) c) (add_le_add_left vr d)
    exact (lt_of_le_of_lt hi h).trans_le lo

theorem tied_iff {p q a b r : ℝ} (ha : 0 ≤ a) (hb : 0 < b) (hr : 0 ≤ r) :
    (∀ x y : ℝ, 0 ≤ x → x ≤ y → y ≤ r →
      value q (a+x) (b+y) < value p (a+x) (b+y)) ↔ q < p := by
  unfold value
  constructor
  · intro h
    have start := h 0 0 le_rfl le_rfl hr
    rw [add_zero, add_zero] at start
    exact lt_of_mul_lt_mul_right start (H_pos ha hb).le
  · intro h x y hx xy _
    exact mul_lt_mul_of_pos_right h (H_pos (add_nonneg ha hx)
      (add_pos_of_pos_of_nonneg hb (hx.trans xy)))

/-- A read incumbent and an unread rival. A maximal rival can coexist
with zero growth of the incumbent. -/
theorem opponent_iff {p q a b r t : ℝ}
    (hp : 0 ≤ p) (hq : 0 ≤ q) (ha : 0 ≤ a) (ab : a ≤ b)
    (hb : b ≤ t-r) (hr : q ≤ r) :
    (∀ x y c d : ℝ, 0 ≤ x → x ≤ y → y ≤ r → b+y ≤ c → q ≤ d-c → d ≤ t →
      value q c d < value p (a+x) (b+y)) ↔ ceiling q t < value p a b := by
  constructor
  · intro h
    have z := h 0 0 (t-q) t le_rfl le_rfl (hq.trans hr)
      (by linarith) (by linarith) le_rfl
    rwa [add_zero,add_zero,(envelope_sharp q t).2] at z
  · intro h x y c d hx xy _ hbc hq' hdt
    have hl := peak_bound hq (le_trans (add_nonneg (ha.trans ab)
      (hx.trans xy)) hbc) hq' hdt
    exact (lt_of_le_of_lt hl h).trans_le (monotone hp ha (ha.trans ab)
      (le_add_of_nonneg_right hx) (le_add_of_nonneg_right (hx.trans xy)))

theorem ceiling_mono {p q t : ℝ} (h : p ≤ q) (ht : q ≤ t) :
    ceiling p t ≤ ceiling q t := by
  unfold ceiling
  exact sub_le_sub_left (pow_le_pow_left (sub_nonneg.mpr ht)
    (sub_le_sub_left h t) 4) _

/-! Instantiation on arbitrary, finite sets of read and unread sites. -/

variable {I J : Type} [Fintype I] [Fintype J]

structure Bank (I : Type) where
  w : I → ℝ
  pos : ∀ i, 0 < w i

namespace Bank

def mass (p : Bank I) := ∑ i, p.w i
def L (p : Bank I) (s : I → ℝ) (x : ℝ) := ∑ i, if s i < x then p.w i else 0
def U (p : Bank I) (s : I → ℝ) (x : ℝ) := ∑ i, if s i ≤ x then p.w i else 0

theorem nonneg (p : Bank I) : 0 ≤ p.mass :=
  sum_nonneg (fun i _ => (p.pos i).le)

theorem part (p : Bank I) (i : I) : p.w i ≤ p.mass :=
  single_le_sum (f := p.w) (fun j _ => (p.pos j).le) (mem_univ i)

theorem span (p : Bank I) (s : I → ℝ) (x : ℝ) :
    0 ≤ p.L s x ∧ p.L s x ≤ p.U s x ∧ p.U s x ≤ p.mass := by
  refine ⟨sum_nonneg (fun i _ => ?_), sum_le_sum (fun i _ => ?_),
    sum_le_sum (fun i _ => ?_)⟩
  · split
    · exact (p.pos i).le
    · exact le_rfl
  · by_cases h : s i < x
    · rw [if_pos h, if_pos h.le]
    · rw [if_neg h]
      split
      · exact (p.pos i).le
      · exact le_rfl
  · split
    · exact le_rfl
    · exact (p.pos i).le

theorem distinct (p : Bank I) (s : I → ℝ) {x y : ℝ} (h : x < y) :
    p.U s x ≤ p.L s y := by
  apply sum_le_sum
  intro i _
  by_cases g : s i ≤ x
  · rw [if_pos g, if_pos (g.trans_lt h)]
  · rw [if_neg g]
    split
    · exact (p.pos i).le
    · exact le_rfl

theorem atom (p : Bank I) (s : I → ℝ) (i : I) :
    p.w i ≤ p.U s (s i) - p.L s (s i) := by
  unfold U L
  rw [← sum_sub_distrib]
  have k := single_le_sum (s := univ)
    (f := fun j => (if s j ≤ s i then p.w j else 0) -
        (if s j < s i then p.w j else 0))
    (fun j _ => by
      dsimp only
      by_cases lt : s j < s i
      · rw [if_pos lt,if_pos lt.le,sub_self]
      · rw [if_neg lt,sub_zero]
        split
        · exact (p.pos j).le
        · exact le_rfl)
    (mem_univ i)
  simpa only [le_refl, if_true, lt_self_iff_false, if_false, sub_zero] using k

theorem occupied (p : Bank I) (s : I → ℝ) (i : I) :
    0 < p.U s (s i) := by
  linarith [(p.span s (s i)).1,p.atom s i,p.pos i]

theorem below (p : Bank I) {x y : ℝ} (h : x < y) :
    p.L (fun _ => x) y = p.mass ∧ p.U (fun _ => x) y = p.mass := by
  simp only [L,U,mass,if_pos h,if_pos h.le,and_self]

theorem above (p : Bank I) {x y : ℝ} (h : x < y) :
    p.L (fun _ => y) x = 0 ∧ p.U (fun _ => y) x = 0 := by
  simp [L,U,not_lt.mpr h.le,not_le.mpr h]

theorem beyond (p : Bank I) (s : I → ℝ) {x : ℝ} (h : ∀ i, s i < x) :
    p.L s x = p.mass ∧ p.U s x = p.mass := by
  constructor
  · exact sum_congr rfl (fun i _ => if_pos (h i))
  · exact sum_congr rfl (fun i _ => if_pos (h i).le)

theorem belowAll (p : Bank I) (s : I → ℝ) {x : ℝ} (h : ∀ i, x < s i) :
    p.L s x = 0 ∧ p.U s x = 0 := by
  constructor
  · exact sum_eq_zero (fun i _ => if_neg (not_lt.mpr (h i).le))
  · exact sum_eq_zero (fun i _ => if_neg (not_le.mpr (h i)))

theorem exists_roof (s : I → ℝ) : ∃ z : ℝ, ∀ i, s i < z := by
  refine ⟨(∑ j, |s j|)+1, fun i => ?_⟩
  have h := single_le_sum (f := fun j => |s j|) (fun j _ => abs_nonneg _) (mem_univ i)
  exact lt_of_le_of_lt ((le_abs_self _).trans h) (lt_add_one _)

def seen (p : Bank I) (q : Bank J) (s : I → ℝ) (u : J → ℝ) (i : I) : ℝ :=
  value (p.w i) (p.L s (s i) + q.L u (s i)) (p.U s (s i) + q.U u (s i))

def weight (p : Bank I) (s : I → ℝ) (i : I) (x : ℝ) : ℝ :=
  value (p.w i) (p.L s (s i)+x) (p.U s (s i)+x)

theorem high_exact (p : Bank I) (q : Bank J) (s : I → ℝ) {i j : I} (h : s i < s j) :
    (∀ u, p.seen q s u i < p.seen q s u j) ↔
      p.weight s i q.mass < p.weight s j q.mass := by
  constructor
  · intro all
    have lo : s i-1 < s i := by linarith
    have k := all (fun _ => s i-1)
    unfold seen at k
    rwa [(q.below lo).1, (q.below lo).2, (q.below (lo.trans h)).1,
         (q.below (lo.trans h)).2] at k
  · intro win u
    have a := p.span s (s i)
    have b := p.span s (s j)
    have c := q.span u (s i)
    have d := q.span u (s j)
    exact (higher_iff (p.pos i).le (p.pos j).le a.1 a.2.1 (p.occupied s i)
      (p.distinct s h) b.2.1 q.nonneg).mpr win _ _ _ _ c.1 c.2.1 (q.distinct u h)
        d.2.1 d.2.2

theorem low_exact (p : Bank I) (q : Bank J) (s : I → ℝ) {i j : I} (h : s i < s j) :
    (∀ u, p.seen q s u j < p.seen q s u i) ↔
      p.weight s j q.mass < p.weight s i 0 := by
  unfold weight
  rw [add_zero, add_zero]
  constructor
  · intro all
    have hi : s i < (s i+s j)/2 := by linarith
    have lo : (s i+s j)/2 < s j := by linarith
    have k := all (fun _ => (s i+s j)/2)
    unfold seen at k
    rwa [(q.below lo).1, (q.below lo).2, (q.above hi).1, (q.above hi).2,
         add_zero, add_zero] at k
  · intro win u
    have a := p.span s (s i)
    have b := p.span s (s j)
    have c := q.span u (s i)
    have d := q.span u (s j)
    exact (lower_iff (p.pos i).le (p.pos j).le a.1 a.2.1
      (p.distinct s h) b.2.1 q.nonneg).mpr win _ _ _ _ c.1 c.2.1 (q.distinct u h)
        d.2.1 d.2.2

theorem tie_exact (p : Bank I) (q : Bank J) (s : I → ℝ) {i j : I} (h : s i = s j) :
    (∀ u, p.seen q s u j < p.seen q s u i) ↔ p.w j < p.w i := by
  unfold seen value
  rw [← h]
  have pos (u : J → ℝ) : 0 < H (p.L s (s i)+q.L u (s i)) (p.U s (s i)+q.U u (s i)) :=
    H_pos (add_nonneg (p.span s _).1 (q.span u _).1)
      (add_pos_of_pos_of_nonneg (p.occupied s i)
        ((q.span u _).1.trans (q.span u _).2.1))
  exact ⟨fun all => lt_of_mul_lt_mul_right (all (fun _ => 0)) (pos _).le,
    fun win u => mul_lt_mul_of_pos_right win (pos u)⟩

theorem max_alone [DecidableEq I] (p : Bank I) (i : I) (z : ℝ) :
    let s : I → ℝ := fun k => if k=i then z+1 else z
    p.L s (s i) = p.mass - p.w i ∧ p.U s (s i) = p.mass := by
  intro s
  have gt : z < z+1 := by linarith
  have at_i : s i = z+1 := if_pos rfl
  rw [at_i]
  constructor
  · let f := fun j => if s j < z+1 then p.w j else 0
    have h : ∑ j ∈ univ.erase i, f j = ∑ j ∈ univ.erase i, p.w j := by
      refine sum_congr rfl (fun j hj => ?_)
      have ne := (mem_erase.mp hj).1
      have he : s j = z := if_neg ne
      exact if_pos (he ▸ gt)
    have k : f i = 0 := if_neg (show ¬ s i < z+1 by rw [at_i]; exact lt_irrefl _)
    have t := sum_erase_add (f:=f) univ (mem_univ i)
    rw [k,add_zero,h] at t
    change (∑ j, f j) = (∑ j, p.w j) - p.w i
    exact eq_sub_iff_add_eq.mpr (t ▸ sum_erase_add (f:=p.w) univ (mem_univ i))
  · refine sum_congr rfl (fun j _ => ?_)
    by_cases ne : j=i
    · subst j
      exact if_pos at_i.le
    · have he : s j = z := if_neg ne
      exact if_pos (he.trans_le gt.le)

theorem unread_exact (p : Bank I) (q : Bank J) (s : I → ℝ) (i : I) (j : J) :
    (∀ u, q.seen p u s j < p.seen q s u i) ↔
      ceiling (q.w j) (p.mass + q.mass) < p.weight s i 0 := by
  classical
  unfold weight
  rw [add_zero,add_zero]
  constructor
  · intro good
    obtain ⟨z,hz⟩ := exists_roof s
    let u := fun k => if k=j then z+1 else z
    have hj : u j = z+1 := if_pos rfl
    have abovei : ∀ k, s i < u k := by
      intro k
      dsimp only [u]
      split
      · linarith [hz i]
      · exact hz i
    have later : ∀ k, s k < u j := by
      intro k
      rw [hj]
      linarith [hz k]
    have al := q.belowAll u abovei
    have bh := p.beyond s later
    have mx : q.L u (u j) = q.mass-q.w j ∧ q.U u (u j) = q.mass := q.max_alone j z
    have k := good u
    unfold seen at k
    rw [al.1, al.2, add_zero, add_zero, bh.1,bh.2,mx.1,mx.2] at k
    rw [show q.mass - q.w j + p.mass = p.mass + q.mass - q.w j by ring,
        add_comm q.mass p.mass, (envelope_sharp _ _).2] at k
    exact k
  · intro win u
    have x := q.span u (u j)
    have y := p.span s (u j)
    have a := p.span s (s i)
    have b := q.span u (s i)
    have peak := peak_bound (q.pos j).le (add_nonneg x.1 y.1)
       (show q.w j ≤ (q.U u (u j)+p.U s (u j))-(q.L u (u j)+p.L s (u j))
         by linarith [q.atom u j,y.2.1])
       (show q.U u (u j)+p.U s (u j) ≤ p.mass+q.mass by linarith [x.2.2,y.2.2])
    have low := monotone (p.pos i).le a.1 (a.1.trans a.2.1)
      (le_add_of_nonneg_right b.1) (le_add_of_nonneg_right (b.1.trans b.2.1))
    exact (lt_of_le_of_lt peak win).trans_le low

def safe (p : Bank I) (q : Bank J) (s : I → ℝ) (i k : I) : Prop :=
  if s i < s k then p.weight s k q.mass < p.weight s i 0
  else if s k < s i then p.weight s k q.mass < p.weight s i q.mass
  else p.w k < p.w i

theorem safe_iff (p : Bank I) (q : Bank J) (s : I → ℝ) (i k : I) :
    (∀ u, p.seen q s u k < p.seen q s u i) ↔ p.safe q s i k := by
  rcases lt_trichotomy (s i) (s k) with h|h|h
  · rw [safe, if_pos h]
    exact p.low_exact q s h
  · rw [safe,if_neg (not_lt.mpr h.ge),if_neg (not_lt.mpr h.le)]
    exact p.tie_exact q s h
  · rw [safe,if_neg (not_lt.mpr h.le),if_pos h]
    exact p.high_exact q s h

/-- Strict stopping for a read site is necessary and sufficient over
*all* real completions of all unread sites, including ties. -/
theorem certificate (p : Bank I) (q : Bank J) (s : I → ℝ) (i : I) :
    (∀ u : J → ℝ,
       (∀ k, k ≠ i → p.seen q s u k < p.seen q s u i) ∧
       (∀ j, q.seen p u s j < p.seen q s u i)) ↔
    (∀ k, k ≠ i → p.safe q s i k) ∧
    (∀ j, ceiling (q.w j) (p.mass + q.mass) < p.weight s i 0) := by
  constructor
  · intro h
    exact ⟨fun k hk => (p.safe_iff q s i k).mp (fun u => (h u).1 k hk),
      fun j => (p.unread_exact q s i j).mp (fun u => (h u).2 j)⟩
  · intro h u
    exact ⟨fun k hk => (p.safe_iff q s i k).mpr (h.1 k hk) u,
      fun j => (p.unread_exact q s i j).mpr (h.2 j) u⟩

end Bank
end EquiSymbol.VisualCompetition
