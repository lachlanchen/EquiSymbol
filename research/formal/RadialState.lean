import Mathlib

/-! Radial state geometry and probability. Source supplied for Lean 4.19/mathlib.
    No incomplete proof tactics or custom axioms. Compiler verification still required. -/
open scoped BigOperators
noncomputable section
namespace RadialState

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

/-- No countably infinite normalized distribution can have a positive uniform floor. -/
theorem no_positive_floor_nat (q : ℕ → ℝ)
    (hprefix : ∀ n, (∑ i ∈ Finset.range n, q i) ≤ 1)
    (d : ℝ) (hd : 0 < d) (hf : ∀ i, d ≤ q i) : False := by
  obtain ⟨n, hn⟩ := exists_nat_gt (1/d)
  have hbig : 1 < (n : ℝ)*d := (div_lt_iff₀ hd).mp hn
  have hs : (∑ i ∈ Finset.range n, d) ≤ ∑ i ∈ Finset.range n, q i :=
    Finset.sum_le_sum (fun i _ => hf i)
  have he : (∑ _i ∈ Finset.range n, d) = (n : ℝ)*d := by simp [nsmul_eq_mul]
  rw [he] at hs
  linarith [hprefix n]

theorem no_uniform_nat (q : ℕ → ℝ)
    (hprefix : ∀ n, (∑ i ∈ Finset.range n, q i) ≤ 1)
    (hpositive : ∃ i, 0 < q i) (hconstant : ∀ i j, q i = q j) : False := by
  obtain ⟨i, hi⟩ := hpositive
  exact no_positive_floor_nat q hprefix (q i) hi (fun j => le_of_eq (hconstant i j))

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

/-- Conditional probability tree. Every internal split can use a different logit. -/
inductive ProbTree where
  | leaf
  | branch (p : ℝ) (left right : ProbTree)

def leaves : ProbTree → List ℝ
  | .leaf => [1]
  | .branch p l r => (leaves l).map (fun x => p*x) ++ (leaves r).map (fun x => (1-p)*x)

def valid : ProbTree → Prop
  | .leaf => True
  | .branch p l r => 0 ≤ p ∧ p ≤ 1 ∧ valid l ∧ valid r

theorem list_sum_scale (p : ℝ) (xs : List ℝ) :
    (xs.map (fun x => p*x)).sum = p*xs.sum := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp only [List.map_cons, List.sum_cons, ih]; ring

theorem leaves_sum (t : ProbTree) : (leaves t).sum = 1 := by
  induction t with
  | leaf => simp [leaves]
  | branch p l r hl hr => simp only [leaves, List.sum_append, list_sum_scale, hl, hr]; ring

theorem leaves_nonneg (t : ProbTree) (ht : valid t) (x : ℝ) (hx : x ∈ leaves t) : 0 ≤ x := by
  induction t generalizing x with
  | leaf => simp [leaves] at hx; subst x; norm_num
  | branch p l r hl hr =>
    change 0 ≤ p ∧ p ≤ 1 ∧ valid l ∧ valid r at ht
    rcases ht with ⟨hp, hp', hvl, hvr⟩
    simp only [leaves, List.mem_append, List.mem_map] at hx
    rcases hx with ⟨y, hy, rfl⟩ | ⟨y, hy, rfl⟩
    · exact mul_nonneg hp (hl hvl y hy)
    · exact mul_nonneg (sub_nonneg.mpr hp') (hr hvr y hy)

def fairTree : ℕ → ProbTree
  | 0 => .leaf
  | n+1 => .branch (1/2) (fairTree n) (fairTree n)

theorem fair_length (n : ℕ) : (leaves (fairTree n)).length = 2^n := by
  induction n with
  | zero => simp [fairTree, leaves]
  | succ n ih => simp only [fairTree, leaves, List.length_append, List.length_map, ih, pow_succ]; omega

theorem fair_leaf (n : ℕ) (x : ℝ) (hx : x ∈ leaves (fairTree n)) : x = (1/2)^n := by
  induction n generalizing x with
  | zero => simpa [fairTree, leaves] using hx
  | succ n ih =>
    simp only [fairTree, leaves, List.mem_append, List.mem_map] at hx
    rcases hx with ⟨y, hy, rfl⟩ | ⟨y, hy, rfl⟩ <;> rw [ih y hy, pow_succ] <;> ring

noncomputable def sigmoid (z : ℝ) : ℝ := Real.exp z / (1 + Real.exp z)
noncomputable def bitLoss (b z : ℝ) : ℝ := Real.log (1 + Real.exp z) - b*z

theorem sigmoid_zero : sigmoid 0 = 1/2 := by norm_num [sigmoid]

theorem sigmoid_smooth : ContDiff ℝ ⊤ sigmoid := by
  unfold sigmoid
  apply ContDiff.div
  · exact Real.contDiff_exp
  · fun_prop
  · intro x; positivity

theorem bitLoss_deriv (b z : ℝ) : HasDerivAt (bitLoss b) (sigmoid z-b) z := by
  have h1 : HasDerivAt (fun x : ℝ => 1+Real.exp x) (Real.exp z) z := by
    simpa using (hasDerivAt_const z (1 : ℝ)).add (Real.hasDerivAt_exp z)
  have h2 : 1+Real.exp z ≠ 0 := by positivity
  have h3 : HasDerivAt (fun x : ℝ => b*x) b z := by
    simpa using (hasDerivAt_id z).const_mul b
  simpa [bitLoss, sigmoid] using (h1.log h2).sub h3

theorem bit_gradient_squared (b : ℝ) (hb : b = 0 ∨ b = 1) : (sigmoid 0-b)^2 = 1/4 := by
  rcases hb with rfl | rfl <;> norm_num [sigmoid_zero]

theorem fair_gradient_norm_sq (L : ℕ) (b : Fin L → ℝ) (hb : ∀ i, b i = 0 ∨ b i = 1) :
    (∑ i, (sigmoid 0-b i)^2) = (L : ℝ)/4 := by
  calc
    _ = ∑ _i : Fin L, (1/4 : ℝ) := Finset.sum_congr rfl (fun i _ => bit_gradient_squared (b i) (hb i))
    _ = _ := by simp [nsmul_eq_mul, div_eq_mul_inv]

/-- Finite partial sums of the unbounded length-prior telescope. -/
theorem telescope (f : ℕ → ℝ) (n : ℕ) :
    (∑ k ∈ Finset.range n, (f k-f (k+1))) = f 0-f n := by
  induction n with
  | zero => simp
  | succ n ih => rw [Finset.sum_range_succ, ih]; ring

#print axioms star_triangle
#print axioms star_relabel
#print axioms kernel_row
#print axioms evolve_closed
#print axioms no_positive_floor_nat
#print axioms skipEquiv
#print axioms leaves_sum
#print axioms fair_leaf
#print axioms sigmoid_smooth
#print axioms bitLoss_deriv
#print axioms fair_gradient_norm_sq
#print axioms telescope
#print axioms l1_contraction
#print axioms kernel_relabel
#print axioms gram_form_pos
#print axioms no_uniform_nat
end RadialState

end
