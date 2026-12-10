import Mathlib

/-! Finite radial state geometry and probability. Source supplied for Lean 4.19/mathlib.
    No incomplete proof tactics or custom axioms. Compiler verification still required. -/
open scoped BigOperators
noncomputable section
namespace FiniteRadial

section Geometry
variable {A : Type*} [DecidableEq A]

/-- Normalized star metric: radius one, integers or any labels as `some`. -/
def star (x y : Option A) : ℕ :=
  if x = y then 0 else if x = none ∨ y = none then 1 else 2

@[simp] theorem star_self (x : Option A) : star x x = 0 := by simp [star]

theorem star_le_two (x y : Option A) : star x y ≤ 2 := by
  unfold star
  split_ifs <;> omega

theorem star_pos (x y : Option A) (h : x ≠ y) : 1 ≤ star x y := by
  simp only [star, if_neg h]
  split_ifs <;> decide

theorem star_zero_iff (x y : Option A) : star x y = 0 ↔ x = y := by
  constructor
  · intro h
    by_contra hn
    have hp := star_pos x y hn
    omega
  · intro h
    subst y
    exact star_self x

theorem star_symm (x y : Option A) : star x y = star y x := by
  by_cases h : x = y
  · subst y
    rfl
  · by_cases hr : x = none ∨ y = none
    · have hr' : y = none ∨ x = none := hr.elim Or.inr Or.inl
      simp [star, h, Ne.symm h, hr, hr']
    · have hr' : ¬ (y = none ∨ x = none) := fun hh => hr (hh.elim Or.inr Or.inl)
      simp [star, h, Ne.symm h, hr, hr']

theorem star_triangle (x y z : Option A) : star x z ≤ star x y + star y z := by
  by_cases hxy : x = y
  · subst y
    simp
  · by_cases hyz : y = z
    · subst z
      simp
    · have h1 := star_pos x y hxy
      have h2 := star_pos y z hyz
      have h3 := star_le_two x z
      omega

theorem star_leaf_leaf (i j : A) (h : i ≠ j) : star (some i) (some j) = 2 := by
  simp [star, h]

@[simp] theorem star_leaf_hub (i : A) : star (some i) none = 1 := by simp [star]

@[simp] theorem star_hub_leaf (i : A) : star none (some i) = 1 := by simp [star]

theorem route_length (i j : A) (h : i ≠ j) :
    star (some i) none + star none (some j) = star (some i) (some j) := by
  simp [star_leaf_leaf i j h]

theorem star_relabel {B : Type*} [DecidableEq B] (e : A ≃ B) (x y : Option A) :
    star (x.map e) (y.map e) = star x y := by
  cases x with
  | none => cases y <;> simp [star]
  | some i =>
    cases y with
    | none => simp [star]
    | some j =>
      by_cases h : i = j
      · subst j
        simp
      · have he : e i ≠ e j := fun hh => h (e.injective hh)
        simp [star, h, he]
end Geometry

section Kernel
variable {A : Type*} [Fintype A] [DecidableEq A]

def kernel (a : ℝ) (q : A → ℝ) (i j : A) : ℝ :=
  (if i = j then 1-a else 0) + a*q j

theorem kernel_nonneg (a : ℝ) (q : A → ℝ) (ha : 0 ≤ a) (ha' : a ≤ 1)
    (hq : ∀ j, 0 ≤ q j) (i j : A) : 0 ≤ kernel a q i j := by
  have h := mul_nonneg ha (hq j)
  unfold kernel
  split_ifs <;> linarith

theorem kernel_row (a : ℝ) (q : A → ℝ) (hq : ∑ j, q j = 1) (i : A) :
    ∑ j, kernel a q i j = 1 := by
  classical
  unfold kernel
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, hq, mul_one]
  have hd : (∑ j : A, if i = j then 1-a else 0) = 1-a := by
    calc
      _ = (if i = i then 1-a else 0) := Finset.sum_eq_single i
        (by intro j hj hji; simp [Ne.symm hji]) (by simp)
      _ = _ := by simp
  rw [hd]
  ring

theorem kernel_offdiag (a : ℝ) (q : A → ℝ) (i j : A) (h : i ≠ j) :
    kernel a q i j = a*q j := by simp [kernel, h]

theorem kernel_floor (a : ℝ) (q : A → ℝ) (ha : a ≤ 1) (i j : A) :
    a*q j ≤ kernel a q i j := by
  unfold kernel
  split_ifs <;> linarith

theorem uniform_offdiag (a : ℝ) (i j k l : A) (hij : i ≠ j) (hkl : k ≠ l) :
    kernel a (fun _ : A => 1 / (Fintype.card A : ℝ)) i j =
    kernel a (fun _ : A => 1 / (Fintype.card A : ℝ)) k l := by
  simp [kernel, hij, hkl]

theorem uniform_normalized [Nonempty A] :
    (∑ _ : A, (1 / (Fintype.card A : ℝ))) = 1 := by
  have hn : Fintype.card A ≠ 0 := Fintype.card_ne_zero
  have hr : (Fintype.card A : ℝ) ≠ 0 := by exact_mod_cast hn
  simp [nsmul_eq_mul, hr, div_eq_mul_inv]

theorem detailed_balance (a : ℝ) (q : A → ℝ) (i j : A) :
    q i * kernel a q i j = q j * kernel a q j i := by
  by_cases h : i = j
  · subst j
    rfl
  · simp [kernel, h, Ne.symm h]
    ring

def advance (a : ℝ) (q mu : A → ℝ) (j : A) : ℝ := ∑ i, mu i * kernel a q i j

theorem advance_apply (a : ℝ) (q mu : A → ℝ) (hm : ∑ i, mu i = 1) (j : A) :
    advance a q mu j = (1-a)*mu j + a*q j := by
  classical
  unfold advance kernel
  simp only [mul_add, Finset.sum_add_distrib]
  have hs : (∑ i : A, mu i * (if i = j then 1-a else 0)) = mu j * (1-a) := by
    calc
      _ = mu j * (if j = j then 1-a else 0) := Finset.sum_eq_single j
        (by intro i hi hij; simp [hij]) (by simp)
      _ = _ := by simp
  have ht : (∑ i : A, mu i * (a*q j)) = a*q j := by
    rw [← Finset.sum_mul, hm, one_mul]
  rw [hs, ht]
  ring

theorem advance_mass (a : ℝ) (q mu : A → ℝ) (hq : ∑ i, q i = 1)
    (hm : ∑ i, mu i = 1) : ∑ j, advance a q mu j = 1 := by
  calc
    _ = ∑ j, ((1-a)*mu j + a*q j) := Finset.sum_congr rfl (fun j _ => advance_apply a q mu hm j)
    _ = 1 := by rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hm, hq]; ring

theorem stationary (a : ℝ) (q : A → ℝ) (hq : ∑ i, q i = 1) (j : A) :
    advance a q q j = q j := by rw [advance_apply a q q hq]; ring

theorem advance_difference (a : ℝ) (q mu nu : A → ℝ)
    (hm : ∑ i, mu i = 1) (hn : ∑ i, nu i = 1) (j : A) :
    advance a q mu j - advance a q nu j = (1-a)*(mu j - nu j) := by
  rw [advance_apply a q mu hm, advance_apply a q nu hn]
  ring

def evolve (a : ℝ) (q mu : A → ℝ) : ℕ → A → ℝ
  | 0 => mu
  | n+1 => advance a q (evolve a q mu n)

theorem evolve_mass (a : ℝ) (q mu : A → ℝ) (hq : ∑ i, q i = 1)
    (hm : ∑ i, mu i = 1) (n : ℕ) : ∑ j, evolve a q mu n j = 1 := by
  induction n with
  | zero => exact hm
  | succ n ih => exact advance_mass a q (evolve a q mu n) hq ih

theorem evolve_closed (a : ℝ) (q mu : A → ℝ) (hq : ∑ i, q i = 1)
    (hm : ∑ i, mu i = 1) (n : ℕ) (j : A) :
    evolve a q mu n j = (1-a)^n * (mu j-q j) + q j := by
  induction n with
  | zero => simp [evolve] <;> ring
  | succ n ih =>
    change advance a q (evolve a q mu n) j = _
    rw [advance_apply a q (evolve a q mu n) (evolve_mass a q mu hq hm n), ih, pow_succ]
    ring
theorem kernel_relabel (a : ℝ) (q : A → ℝ) (e : A ≃ A) (i j : A) :
    kernel a (fun k => q (e.symm k)) (e i) (e j) = kernel a q i j := by
  by_cases h : i = j
  · subst j
    simp [kernel]
  · have he : e i ≠ e j := fun hh => h (e.injective hh)
    simp [kernel, h, he]

theorem l1_contraction (a : ℝ) (q mu nu : A → ℝ) (ha : a ≤ 1)
    (hm : ∑ i, mu i = 1) (hn : ∑ i, nu i = 1) :
    (∑ j, |advance a q mu j - advance a q nu j|) =
    (1-a)*(∑ j, |mu j - nu j|) := by
  calc
    _ = ∑ j, (1-a)*|mu j - nu j| := Finset.sum_congr rfl (fun j _ => by
      rw [advance_difference a q mu nu hm hn j, abs_mul, abs_of_nonneg (sub_nonneg.mpr ha)])
    _ = _ := by rw [Finset.mul_sum]
end Kernel

/-- A direct sampler for all destinations except the current label. -/
def skipRank (i r : ℕ) : ℕ := if r < i then r else r+1

def unskipRank (i j : ℕ) : ℕ := if j < i then j else j-1

theorem skip_not_self (i r : ℕ) : skipRank i r ≠ i := by
  unfold skipRank
  split_ifs <;> omega

theorem skip_bound (N i r : ℕ) (hr : r < N) : skipRank i r < N+1 := by
  unfold skipRank
  split_ifs <;> omega

theorem unskip_bound (N i j : ℕ) (hi : i < N+1) (hj : j < N+1) (hne : j ≠ i) :
    unskipRank i j < N := by
  unfold unskipRank
  split_ifs <;> omega

theorem unskip_skip (i r : ℕ) : unskipRank i (skipRank i r) = r := by
  unfold unskipRank skipRank
  split_ifs <;> omega

theorem skip_unskip (i j : ℕ) (hne : j ≠ i) : skipRank i (unskipRank i j) = j := by
  unfold skipRank unskipRank
  split_ifs <;> omega

def skipEquiv (N : ℕ) (i : Fin (N+1)) : Fin N ≃ {j : Fin (N+1) // j ≠ i} where
  toFun r := ⟨⟨skipRank i.val r.val, skip_bound N i.val r.val r.isLt⟩,
    fun h => skip_not_self i.val r.val (congrArg Fin.val h)⟩
  invFun j := ⟨unskipRank i.val j.val.val, unskip_bound N i.val j.val.val i.isLt j.val.isLt
    (fun h => j.property (Fin.ext h))⟩
  left_inv r := by apply Fin.ext; exact unskip_skip i.val r.val
  right_inv j := by
    apply Subtype.ext
    apply Fin.ext
    exact skip_unskip i.val j.val.val (fun h => j.property (Fin.ext h))

/-- Algebraic positive definiteness of the equidistant Gram form. The
    finite-dimensional rank consequence is proved in the accompanying text. -/
theorem gram_form_pos (n : ℕ) (c : ℝ) (hc : 0 < c) (x : Fin n → ℝ)
    (hx : ∃ i, x i ≠ 0) :
    0 < c^2/2*((∑ i, (x i)^2) + (∑ i, x i)^2) := by
  obtain ⟨i, hi⟩ := hx
  have hpi : 0 < (x i)^2 := sq_pos_of_ne_zero hi
  have hle : (x i)^2 ≤ ∑ j, (x j)^2 :=
    Finset.single_le_sum (fun j _ => sq_nonneg (x j)) (Finset.mem_univ i)
  have hp : 0 < ∑ j, (x j)^2 := lt_of_lt_of_le hpi hle
  have hsum : 0 < (∑ j, (x j)^2) + (∑ j, x j)^2 :=
    add_pos_of_pos_of_nonneg hp (sq_nonneg _)
  exact mul_pos (by positivity) hsum


section Simplex
variable {A : Type*} [Fintype A] [DecidableEq A]

def eye (i k : A) : ℝ := if i = k then 1 else 0

theorem eye_sum (i : A) : ∑ k, eye i k = 1 := by
  classical
  calc
    _ = eye i i := Finset.sum_eq_single i
      (by intro k hk hki; simp [eye, Ne.symm hki]) (by simp)
    _ = 1 := by simp [eye]

def centered (i k : A) : ℝ := eye i k - 1 / (Fintype.card A : ℝ)

theorem centered_diff (i j k : A) : centered i k - centered j k = eye i k - eye j k := by
  unfold centered
  ring

theorem eye_sq (i k : A) : (eye i k)^2 = eye i k := by
  by_cases h : i = k <;> simp [eye, h]

theorem eye_offprod (i j k : A) (h : i ≠ j) : eye i k * eye j k = 0 := by
  by_cases hi : i = k
  · have hj : j ≠ k := fun e => h (hi.trans e.symm)
    simp [eye, hi, hj]
  · simp [eye, hi]

theorem simplex_sqdist (i j : A) (h : i ≠ j) :
    (∑ k, (centered i k - centered j k)^2) = 2 := by
  calc
    _ = ∑ k, (eye i k + eye j k) := Finset.sum_congr rfl (fun k _ => by
      rw [centered_diff]
      have hi := eye_sq i k
      have hj := eye_sq j k
      have hz := eye_offprod i j k h
      nlinarith only [hi,hj,hz])
    _ = 2 := by rw [Finset.sum_add_distrib, eye_sum, eye_sum]; norm_num

theorem simplex_self (i : A) : (∑ k, (centered i k - centered i k)^2) = 0 := by simp

theorem centered_relabel (e : A ≃ A) (i k : A) : centered (e i) (e k) = centered i k := by
  by_cases h : i = k
  · subst k; simp [centered, eye]
  · have he : e i ≠ e k := fun hh => h (e.injective hh)
    simp [centered, eye, h, he]

/-- Differences of two cross-entropy gradients at the same categorical distribution. -/
theorem gradient_difference (p : A → ℝ) (i j k : A) :
    (p k - eye i k) - (p k - eye j k) = eye j k - eye i k := by ring

theorem gradient_sqdist (p : A → ℝ) (i j : A) (h : i ≠ j) :
    (∑ k, ((p k - eye i k) - (p k - eye j k))^2) = 2 := by
  calc
    _ = ∑ k, (centered j k - centered i k)^2 := Finset.sum_congr rfl (fun k _ => by rw [gradient_difference, centered_diff])
    _ = 2 := simplex_sqdist j i (Ne.symm h)

/-- A copy distribution is the pushforward of a distribution over positions. -/
def copyMass {T : Type*} [Fintype T] (x : T → A) (w : T → ℝ) (j : A) : ℝ := ∑ t, w t * eye (x t) j

theorem copy_mass_normalized {T : Type*} [Fintype T] (x : T → A) (w : T → ℝ)
    (hw : ∑ t, w t = 1) : ∑ j, copyMass x w j = 1 := by
  classical
  unfold copyMass
  rw [Finset.sum_comm]
  calc
    _ = ∑ t, w t := Finset.sum_congr rfl (fun t _ => by rw [← Finset.mul_sum, eye_sum, mul_one])
    _ = 1 := hw

theorem copy_mass_nonneg {T : Type*} [Fintype T] (x : T → A) (w : T → ℝ)
    (hw : ∀ t, 0 ≤ w t) (j : A) : 0 ≤ copyMass x w j := by
  unfold copyMass
  apply Finset.sum_nonneg
  intro t ht
  apply mul_nonneg (hw t)
  by_cases h : x t = j <;> simp [eye,h]

theorem copy_relabel {T : Type*} [Fintype T] (e : A ≃ A) (x : T → A) (w : T → ℝ) (j : A) :
    copyMass (fun t => e (x t)) w (e j) = copyMass x w j := by
  unfold copyMass
  apply Finset.sum_congr rfl
  intro t ht
  by_cases h : x t = j
  · simp [eye,h]
  · have he : e (x t) ≠ e j := fun hh => h (e.injective hh)
    simp [eye,h,he]
end Simplex

section Mixtures
variable {A : Type*} [Fintype A] [DecidableEq A] [Nonempty A]

def mix (e l : ℝ) (q c : A → ℝ) (j : A) : ℝ := (1-e)*((1-l)*q j+l*c j)+e*(1/(Fintype.card A : ℝ))

theorem mix_normalized (e l : ℝ) (q c : A → ℝ) (hq : ∑ j, q j = 1) (hc : ∑ j, c j = 1) : ∑ j, mix e l q c j = 1 := by
  unfold mix
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hq, hc, uniform_normalized]
  ring

theorem mix_floor (e l : ℝ) (q c : A → ℝ) (he : e ≤ 1) (hl : 0 ≤ l) (hl' : l ≤ 1)
    (hq : ∀ j, 0 ≤ q j) (hc : ∀ j, 0 ≤ c j) (j : A) : e*(1/(Fintype.card A : ℝ)) ≤ mix e l q c j := by
  have h : 0 ≤ (1-e)*((1-l)*q j+l*c j) := mul_nonneg (sub_nonneg.mpr he) (add_nonneg (mul_nonneg (sub_nonneg.mpr hl') (hq j)) (mul_nonneg hl (hc j)))
  unfold mix
  linarith

theorem mix_uniform (e l : ℝ) (j : A) : mix e l (fun _ => 1/(Fintype.card A : ℝ)) (fun _ => 1/(Fintype.card A : ℝ)) j = 1/(Fintype.card A : ℝ) := by
  unfold mix
  ring

theorem copy_improvement (l q c : ℝ) (hl : 0 ≤ l) (h : q ≤ c) : q ≤ (1-l)*q+l*c := by
  nlinarith [mul_nonneg hl (sub_nonneg.mpr h)]

end Mixtures

section Grouping
variable {G R : Type*} [Fintype G] [Fintype R]

def joint (a : G → ℝ) (b : G → R → ℝ) (g : G) (r : R) : ℝ := a g * b g r

theorem joint_normalized (a : G → ℝ) (b : G → R → ℝ) (ha : ∑ g, a g = 1) (hb : ∀ g, ∑ r, b g r = 1) :
    (∑ g, ∑ r, joint a b g r) = 1 := by
  calc
    _ = ∑ g, a g := Finset.sum_congr rfl (fun g _ => by unfold joint; rw [← Finset.mul_sum, hb g, mul_one])
    _ = 1 := ha

theorem joint_nonneg (a : G → ℝ) (b : G → R → ℝ) (ha : ∀ g, 0 ≤ a g) (hb : ∀ g r, 0 ≤ b g r) (g : G) (r : R) : 0 ≤ joint a b g r := mul_nonneg (ha g) (hb g r)

/-- Subtree-size correction makes each leaf uniform, even with unequal group sizes. -/
theorem size_corrected_leaf (N s : ℝ) (hs : s ≠ 0) : (s/N)*(1/s) = 1/N := by
  by_cases hn : N = 0
  · simp [hn]
  · field_simp <;> ring

theorem size_corrected_root {G : Type*} [Fintype G] (s : G → ℝ) (N : ℝ) (hn : N ≠ 0) (h : ∑ g, s g = N) :
    (∑ g, s g / N) = 1 := by
  rw [← Finset.sum_div, h, div_self hn]

end Grouping

#print axioms simplex_sqdist
#print axioms gradient_sqdist
#print axioms skipEquiv
#print axioms copy_mass_normalized
#print axioms mix_normalized
#print axioms joint_normalized
#print axioms size_corrected_leaf
end FiniteRadial
