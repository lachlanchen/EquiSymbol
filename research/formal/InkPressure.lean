import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Lattice
import Mathlib.Data.Fintype.Basic
import Mathlib.Tactic.Linarith

/-!
A fixed direction of a pen uses a finite neighbourhood containing the
current pixel. Analyse the transformation before resampling or rounding.
The amount can vary from point to point when it is common to both inputs.
-/

noncomputable section
namespace EquiSymbol.InkPressure

variable {ι : Type} (N : ι → Finset ι) (centre : ∀ i, i ∈ N i)

def peak (x : ι → ℝ) (i : ι) : ℝ :=
  (N i).sup' ⟨i, centre i⟩ x

def spread (a x : ι → ℝ) (i : ι) :=
  (1 - a i) * x i + a i * peak N centre x i

/-- Contraction of ink is dilation after reversing brightness. -/
def pass (light : Bool) (a x : ι → ℝ) :=
  if light then -spread N centre a (-x) else spread N centre a x

theorem offset (a x y : ι → ℝ) (d : ℝ)
    (ha : ∀ i, 0 ≤ a i ∧ a i ≤ 1) (h : ∀ i, x i ≤ y i + d) (i : ι) :
    spread N centre a x i ≤ spread N centre a y i + d := by
  have step : peak N centre x i ≤ peak N centre y i + d := by
    refine (Finset.sup'_le_iff _ _).2 ?_
    exact fun j hj => (h j).trans (add_le_add_right (Finset.le_sup' y hj) d)
  unfold spread
  have h0 := mul_le_mul_of_nonneg_left (h i) (sub_nonneg.mpr (ha i).2)
  have h1 := mul_le_mul_of_nonneg_left step (ha i).1
  linarith only [h0, h1]

/-- A local pen cannot amplify a uniform absolute input error. -/
theorem close (a x y : ι → ℝ) (d : ℝ) (light : Bool)
    (ha : ∀ i, 0 ≤ a i ∧ a i ≤ 1) (h : ∀ i, |x i - y i| ≤ d) (i : ι) :
    |pass N centre light a x i - pass N centre light a y i| ≤ d := by
  have xy (j : ι) := (abs_le.mp (h j)).2
  have yx (j : ι) := (abs_le.mp (h j)).1
  cases light
  · have h0 := offset N centre a x y d ha (fun j => by linarith [xy j]) i
    have h1 := offset N centre a y x d ha (fun j => by linarith [yx j]) i
    simp only [pass, Bool.false_eq_true, if_false]
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  · have h0 := offset N centre a (-x) (-y) d ha
      (fun j => by simp only [Pi.neg_apply]; linarith [yx j]) i
    have h1 := offset N centre a (-y) (-x) d ha
      (fun j => by simp only [Pi.neg_apply]; linarith [xy j]) i
    simp only [pass, if_true, Pi.neg_apply]
    exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- At a largest disputed intensity the lower signal cannot have a greater peak. -/
theorem separate (a x y : ι → ℝ) (i : ι)
    (ha : 0 ≤ a i ∧ a i < 1) (hi : y i < x i)
    (top : ∀ j, x j ≠ y j → y j ≤ x i) :
    spread N centre a y i < spread N centre a x i := by
  have h : peak N centre y i ≤ peak N centre x i := by
    refine (Finset.sup'_le_iff _ _).2 ?_
    intro j hj
    by_cases e : x j = y j
    · rw [← e]
      exact Finset.le_sup' x hj
    exact (top j e).trans (Finset.le_sup' x (centre i))
  exact add_lt_add_of_lt_of_le
    (mul_lt_mul_of_pos_left hi (sub_pos.mpr ha.2)) (mul_le_mul_of_nonneg_left h ha.1)

theorem recover [Fintype ι] (a : ι → ℝ) (ha : ∀ i, 0 ≤ a i ∧ a i < 1) :
    Function.Injective (spread N centre a) := by
  classical
  intro x y same
  by_contra bad
  let D := Finset.univ.filter fun i => x i ≠ y i
  have ne : D.Nonempty := by
    obtain ⟨i,hi⟩ := Function.ne_iff.mp bad
    exact ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ _,hi⟩⟩
  obtain ⟨i,hi,top⟩ := D.exists_max_image (fun j => max (x j) (y j)) ne
  have rank (j : ι) (h : x j ≠ y j) : max (x j) (y j) ≤ max (x i) (y i) :=
    top j (Finset.mem_filter.mpr ⟨Finset.mem_univ _, h⟩)
  rcases lt_or_gt_of_ne (Finset.mem_filter.mp hi).2 with less | more
  · have lt := separate N centre a y x i (ha i) less
      (fun j hj => (le_max_left _ _).trans ((rank j hj.symm).trans_eq (max_eq_right less.le)))
    exact lt.ne (congrFun same i)
  · have lt := separate N centre a x y i (ha i) more
      (fun j hj => (le_max_right _ _).trans ((rank j hj).trans_eq (max_eq_left more.le)))
    exact lt.ne (congrFun same.symm i)

theorem direction [Fintype ι] (light : Bool) (a : ι → ℝ) (ha : ∀ i, 0 ≤ a i ∧ a i < 1) :
    Function.Injective (pass N centre light a) := by
  cases light
  · exact recover N centre a ha
  intro x y h
  simp only [pass, if_true, neg_inj] at h
  exact neg_injective (recover N centre a ha h)

/-- Both orthogonal passes together keep all input information with a fixed pen. -/
theorem two_axes [Fintype ι] (M : ι → Finset ι) (self : ∀ i, i ∈ M i)
    (p q : Bool) (a b : ι → ℝ) (ha : ∀ i, 0 ≤ a i ∧ a i < 1)
    (hb : ∀ i, 0 ≤ b i ∧ b i < 1) :
    Function.Injective (pass M self q b ∘ pass N centre p a) :=
  (direction M self q b hb).comp (direction N centre p a ha)

/-- Bounds implied by the observation and already recovered neighbours. -/
def possible (a x : ι → ℝ) (known : ι → Prop) (i : ι) (v : ℝ) : Prop :=
  v ≤ spread N centre a x i ∧
  ∀ j ∈ N i, known j → (1-a i)*v + a i*x j ≤ spread N centre a x i

theorem original_possible (a x : ι → ℝ) (known : ι → Prop)
    (i : ι) (ha : 0 ≤ a i) : possible N centre a x known i (x i) := by
  have larger : x i ≤ peak N centre x i := Finset.le_sup' x (centre i)
  constructor
  · unfold spread
    linarith only [mul_le_mul_of_nonneg_left larger ha]
  intro j hj _
  exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (Finset.le_sup' x hj) ha)

/-- Take the highest remaining upper bound. Known neighbours use the
observation inequalities, unknown neighbours are bounded by its value. -/
theorem next_pixel (a x u : ι → ℝ) (known : ι → Prop) (i : ι)
    (ha : 0 ≤ a i ∧ a i < 1) (todo : ¬ known i)
    (upper : ∀ j, ¬ known j → x j ≤ u j)
    (best : ∀ j, ¬ known j → u j ≤ u i)
    (fits : possible N centre a x known i (u i)) : u i = x i := by
  apply le_antisymm _ (upper i todo)
  obtain ⟨j,hj,e⟩ := Finset.exists_mem_eq_sup' (show (N i).Nonempty from ⟨i, centre i⟩) x
  have hpeak : peak N centre x i = x j := e
  by_cases old : known j
  · have h := fits.2 j hj old
    unfold spread at h
    rw [hpeak] at h
    exact le_of_mul_le_mul_left (le_of_add_le_add_right h) (sub_pos.mpr ha.2)
  have h := (upper j old).trans (best j old)
  have bound := fits.1
  unfold spread at bound
  rw [hpeak] at bound
  apply le_of_mul_le_mul_left _ (sub_pos.mpr ha.2)
  linarith only [bound, mul_le_mul_of_nonneg_left h ha.1]

/-- A pen can pull a low value inside a rounding bin even though the
unrounded signal distinguishes the inputs. -/
theorem rounding_boundary (a : ℝ) (lo : (1:ℝ)/2 < a) (hi : a < 1) :
    (1:ℝ)/2 < (1-a)*0 + a*1 ∧ (1-a)*0 + a*1 < (1-a)*1+a*1 := by
  constructor <;> linarith

end EquiSymbol.InkPressure
