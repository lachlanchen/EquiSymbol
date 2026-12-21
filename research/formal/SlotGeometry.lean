import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.FinCases
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! Geometry of a prediction target internal to one visual page.
Use vectors already divided by the square root of the feature dimension.
The supporting alphabet need not be shared between pages. -/

noncomputable section
namespace EquiSymbol.SlotGeometry

variable {I J : Type} [Fintype I] [Fintype J]

def brier (e : I → ℝ) := ∑ i, e i ^ 2

def latent (e : I → ℝ) (x : I → J → ℝ) :=
  ∑ k, (∑ i, e i * x i k) ^ 2

def distance (x : I → J → ℝ) (i j : I) :=
  ∑ k, (x i k - x j k)^2 / 2

def pair (e : I → ℝ) (D : I → I → ℝ) :=
  ∑ i, ∑ j, e i * e j * D i j


theorem coordinate (e v : I → ℝ) (h : ∑ i, e i = 0) :
    (∑ i, e i * v i)^2 =
    - ∑ i, ∑ j, e i * e j * ((v i - v j)^2 / 2) := by
  have sub : ∀ i j, e i * e j * ((v i-v j)^2 / 2) =
      (e i * v i^2 / 2)*e j + e i*(e j * v j^2 / 2) - (e i*v i)*(e j*v j) := by
    intros
    ring
  simp_rw [sub, Finset.sum_sub_distrib, Finset.sum_add_distrib]
  simp only [← Finset.mul_sum, ← Finset.sum_mul, h, zero_mul, mul_zero, Finset.sum_const_zero]
  ring

/-- No orientation or origin of the teacher features enters the objective. -/
theorem distance_form (e : I → ℝ) (x : I → J → ℝ) (h : ∑ i, e i = 0) :
    latent e x = -pair e (distance x) := by
  unfold latent pair distance
  simp only [Finset.mul_sum]
  rw [← Finset.sum_neg_distrib]
  conv_rhs =>
    arg 2
    ext i
    rw [Finset.sum_comm]
  simp_rw [← Finset.sum_neg_distrib]
  rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ)]
  apply Finset.sum_congr rfl
  intro k _
  simpa only [Finset.sum_neg_distrib] using coordinate e (fun i => x i k) h

variable [DecidableEq I]

def regular (a : ℝ) (i j : I) := if i = j then 0 else a

theorem row (e : I → ℝ) (a : ℝ) (i : I) :
    (∑ j, e i * e j * regular a i j) =
    e i * a * (∑ j, e j) - a * e i^2 := by
  have diff : ∀ j, e i * e j * regular a i j =
      e i * a * e j - (if i=j then a * e i^2 else 0) := by
    intro j
    unfold regular
    by_cases h : i = j
    · subst j
      simp
      ring
    · simp [h]
      ring
  simp_rw [diff]
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, Fintype.sum_ite_eq]

theorem regular_sum (e : I → ℝ) (a : ℝ) :
    pair e (regular a) = a * ((∑ i, e i)^2 - brier e) := by
  unfold pair brier
  simp_rw [row]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul, ← Finset.mul_sum]
  ring

theorem equidistant (e : I → ℝ) (x : I → J → ℝ) (h : ∑ i, e i = 0)
    (a : ℝ) (heq : ∀ i j, i ≠ j → distance x i j = a) :
    latent e x = a * brier e := by
  have eq : distance x = regular a := by
    funext i j
    by_cases hij : i = j
    · subst j
      simp [distance, regular]
    · simp [regular, hij, heq i j hij]
  rw [distance_form e x h, eq, regular_sum, h]
  ring

/-- A pair has just one distance. A cyclic relabelling cannot change this loss. -/
theorem two_marks (e : Bool → ℝ) (x : Bool → J → ℝ) (h : ∑ i, e i = 0) :
    latent e x = distance x false true * brier e := by
  apply equidistant e x h
  intro i j ne
  cases i <;> cases j
  · exact (ne rfl).elim
  · rfl
  · unfold distance
    exact Finset.sum_congr rfl fun k _ => by ring
  · exact (ne rfl).elim

theorem zero_mass (p : I → ℝ) (y : I) (hp : ∑ i, p i = 1) :
    ∑ i, (p i - if y = i then (1:ℝ) else 0) = 0 := by
  rw [Finset.sum_sub_distrib, hp, Fintype.sum_ite_eq]
  ring

/-- A page-specific error budget for replacing geometric prediction by
one weighted quadratic score. Only the spread among distinct pairs matters. -/
theorem spread_bound (e : I → ℝ) (x : I → J → ℝ) (h : ∑ i, e i = 0)
    (a r : ℝ) (spread : ∀ i j, i ≠ j → |distance x i j - a| ≤ r) :
    |latent e x - a * brier e| ≤ r * ((∑ i, |e i|)^2 - brier e) := by
  have norm : brier (fun i => |e i|) = brier e := by simp [brier, sq_abs]
  have approx : pair e (regular a) = -(a * brier e) := by
    rw [regular_sum, h]
    ring
  have term : ∀ i j, |e i * e j * (regular a i j - distance x i j)| ≤
      |e i| * |e j| * regular r i j := by
    intro i j
    by_cases same : i = j
    · subst j
      simp [distance, regular]
    · rw [abs_mul, abs_mul, abs_sub_comm]
      apply mul_le_mul_of_nonneg_left _ (mul_nonneg (abs_nonneg _) (abs_nonneg _))
      simpa only [regular, if_neg same] using spread i j same
  have cancel : latent e x - a * brier e =
      pair e (fun i j => regular a i j - distance x i j) := by
    rw [distance_form e x h]
    have dif : pair e (fun i j => regular a i j - distance x i j) =
        pair e (regular a) - pair e (distance x) := by
      simp only [pair, mul_sub, Finset.sum_sub_distrib]
    rw [dif, approx]
    ring
  rw [cancel, ← norm, ← regular_sum]
  unfold pair
  refine le_trans (Finset.abs_sum_le_sum_abs _ _) (Finset.sum_le_sum ?_)
  intro i _
  exact le_trans (Finset.abs_sum_le_sum_abs _ _) (Finset.sum_le_sum fun j _ => term i j)

/-- The residual of one labelled example has only one possible negative entry. -/
theorem one_label (e : I → ℝ) (y : I) (h : ∑ i, e i = 0)
    (hy : e y ≤ 0) (hp : ∀ i, y ≠ i → 0 ≤ e i)
    (n : Fintype.card I ≤ 4) : (∑ i, |e i|)^2 ≤ 3 * brier e := by
  have abs : (∑ i, |e i|) = -(2 * e y) := by
    have term : ∀ i, |e i| = e i - if y=i then 2 * e y else 0 := by
      intro i
      by_cases heq : y = i
      · subst i
        rw [abs_of_nonpos hy, if_pos rfl]
        ring
      · rw [abs_of_nonneg (hp i heq), if_neg heq, sub_zero]
    simp_rw [term]
    rw [Finset.sum_sub_distrib, h, Fintype.sum_ite_eq, zero_sub]
  let rest := Finset.univ.erase y
  have size : (rest.card : ℝ) ≤ 3 := by
    have small : rest.card ≤ 3 := by
      dsimp only [rest]
      rw [Finset.card_erase_of_mem (Finset.mem_univ y), Finset.card_univ]
      exact Nat.sub_le_sub_right n 1
    exact_mod_cast small
  have total : ∑ i ∈ rest, e i = -e y := by
    have split := Finset.sum_erase_add (f := e) Finset.univ (Finset.mem_univ y)
    rw [h] at split
    exact eq_neg_of_add_eq_zero_left split
  have power : (∑ i ∈ rest, e i^2) + e y^2 = brier e :=
    Finset.sum_erase_add (f := fun i => e i^2) Finset.univ (Finset.mem_univ y)
  have pos : 0 ≤ ∑ i ∈ rest, e i^2 := Finset.sum_nonneg fun i _ => sq_nonneg (e i)
  have cs := Finset.sum_mul_sq_le_sq_mul_sq rest (fun _ => (1:ℝ)) e
  simp only [one_mul, one_pow, Finset.sum_const, nsmul_eq_mul, mul_one, total, neg_sq] at cs
  have bound := cs.trans (mul_le_mul_of_nonneg_right size pos)
  rw [abs]
  linarith

theorem four_or_fewer (e : I → ℝ) (y : I) (h : ∑ i, e i = 0)
    (hy : e y ≤ 0) (hp : ∀ i, y ≠ i → 0 ≤ e i)
    (n : Fintype.card I ≤ 4) (x : I → J → ℝ) (a r : ℝ) (hr : 0 ≤ r)
    (spread : ∀ i j, i ≠ j → |distance x i j - a| ≤ r) :
    |latent e x - a * brier e| ≤ 2*r*brier e := by
  refine (spread_bound e x h a r spread).trans ?_
  have u := mul_le_mul_of_nonneg_left (one_label e y h hy hp n) hr
  linarith

/-- Question-independent addressing cannot solve both questions about different places. -/
theorem paired {A : Type} (p q : A) (different : p ≠ q) (pick : Bool → A)
    (blind : pick false = pick true) : ¬ (pick false = p ∧ pick true = q) := by
  rintro ⟨rfl, rfl⟩
  exact different blind

def corner (i k : Fin 4) : ℝ :=
  if i = 0 then 0 else if k = 0 then 2 else if k = i then 1 else 0

def residual (i : Fin 4) : ℝ := if i = 0 then -3/4 else 1/4

/-- The factor two is attained by a uniform forecast. Each distance occurs
three times among the six unordered pairs, so 7/4 is their actual mean. -/
theorem sharp :
    (∀ i j : Fin 4, i ≠ j → |distance corner i j - 7/4| = 3/4) ∧
    0 < brier residual ∧
    |latent residual corner - 7/4 * brier residual| = 2*(3/4)*brier residual := by
  constructor
  · intro i j ne
    fin_cases i <;> fin_cases j <;> norm_num [distance, corner, Fin.sum_univ_succ,
      Fin.ext_iff, Fin.val_succ, abs_of_neg, abs_of_pos] at *
  · norm_num [brier, residual, latent, corner, Fin.sum_univ_succ, Fin.ext_iff,
        Fin.val_succ, abs_of_pos]

end EquiSymbol.SlotGeometry
