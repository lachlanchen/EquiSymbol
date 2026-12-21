import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Predicting a law of visible beginnings at several resolutions. The isolates of
a path are the levels at which no other path shares its prefix. A small enough
total distance forces a unique majority for the supervised action. This is a
test at a specified history and makes no assumption about the correctness of
any annotation or about performance after changing that history.
-/

noncomputable section
namespace EquiSymbol.InkPrediction

open Finset Real

variable {I G L : Type}

def overlap (u : Finset I) (p q : I → ℝ) : ℝ :=
  ∑ i ∈ u, √(p i) * √(q i)

def Law (u : Finset I) (p : I → ℝ) : Prop :=
  (∀ i ∈ u, 0 ≤ p i) ∧ ∑ i ∈ u, p i = 1

def cap (t : ℝ) : ℝ := √(1/2 + √(t * (1-t)))

theorem winner_mass (p : ℝ) (h : 0 ≤ p) : 1/2 < 3/5 + 2/5 * p := by
  linarith

theorem common_block (u : Finset I) (p q : I → ℝ)
    (hp : ∀ i ∈ u, 0 ≤ p i) (hq : ∀ i ∈ u, 0 ≤ q i) :
    overlap u p q ≤ √(∑ i ∈ u, p i) * √(∑ i ∈ u, q i) := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq u (fun i => √(p i)) (fun i => √(q i))
  have a : ∑ i ∈ u, √(p i) ^ 2 = ∑ i ∈ u, p i :=
    sum_congr rfl fun i hi => sq_sqrt (hp i hi)
  have b : ∑ i ∈ u, √(q i) ^ 2 = ∑ i ∈ u, q i :=
    sum_congr rfl fun i hi => sq_sqrt (hq i hi)
  rw [a,b] at h
  rw [← Real.sqrt_mul (sum_nonneg hp)]
  exact Real.le_sqrt_of_sq_le h

theorem pooled [DecidableEq G] (u : Finset I) (v : Finset G)
    (k : I → G) (maps : ∀ i ∈ u, k i ∈ v) (p q : I → ℝ)
    (hp : ∀ i ∈ u, 0 ≤ p i) (hq : ∀ i ∈ u, 0 ≤ q i) :
    overlap u p q ≤ overlap v (fun j => ∑ i ∈ u with k i = j, p i)
                              (fun j => ∑ i ∈ u with k i = j, q i) := by
  unfold overlap
  rw [← sum_fiberwise_of_maps_to maps (fun i => √(p i) * √(q i))]
  exact sum_le_sum fun j _ => common_block _ p q
    (fun i hi => hp i (mem_filter.mp hi).1) (fun i hi => hq i (mem_filter.mp hi).1)

theorem unit_cap {u : Finset I} {p q : I → ℝ} (hp : Law u p) (hq : Law u q) :
    overlap u p q ≤ 1 := by
  have h := common_block u p q hp.1 hq.1
  simpa only [hp.2, hq.2, Real.sqrt_one, one_mul] using h

theorem square_cost {u : Finset I} {p q : I → ℝ} (hp : Law u p) (hq : Law u q) :
    ∑ i ∈ u, (√(p i) - √(q i))^2 = 2 * (1 - overlap u p q) := by
  have h : ∑ i ∈ u, (√(p i) - √(q i))^2 =
      ∑ i ∈ u, (p i + q i - 2 * (√(p i) * √(q i))) := by
    apply sum_congr rfl
    intro i hi
    rw [sub_sq, sq_sqrt (hp.1 i hi), sq_sqrt (hq.1 i hi)]
    ring
  rw [h, sum_sub_distrib, sum_add_distrib, hp.2, hq.2, ← mul_sum]
  unfold overlap
  ring

theorem binary_bound {t z : ℝ} (ht : 1/2 ≤ t) (hu : t ≤ 1)
    (hz : 0 ≤ z) (hv : z ≤ 1/2) :
    √t * √z + √(1-t) * √(1-z) ≤ cap t := by
  have ab : 0 ≤ t := by linarith
  have cd : 0 ≤ 1-z := by linarith
  have ef : 0 ≤ 1-t := sub_nonneg.mpr hu
  have a : √z * √(1-z) ≤ 1/2 := by
    nlinarith only [Real.sq_sqrt hz, Real.sq_sqrt cd, sq_nonneg (√z - √(1-z))]
  have b := mul_le_mul_of_nonneg_left a
    (mul_nonneg (sqrt_nonneg t) (sqrt_nonneg (1-t)))
  have c := mul_nonneg (sub_nonneg.mpr ht) (sub_nonneg.mpr hv)
  unfold cap
  rw [Real.sqrt_mul ab]
  apply Real.le_sqrt_of_sq_le
  rw [add_sq, mul_pow, mul_pow, sq_sqrt ab, sq_sqrt hz, sq_sqrt ef, sq_sqrt cd]
  linarith only [b,c]

theorem binary_tie {t : ℝ} (ht : 0 ≤ t) (hu : t ≤ 1) :
    √t * √(1/2) + √(1-t) * √(1/2) = cap t := by
  have ha := sqrt_nonneg (1/2 : ℝ)
  unfold cap
  symm
  rw [Real.sqrt_mul ht]
  apply (Real.sqrt_eq_iff_eq_sq
    (add_nonneg (by norm_num) (mul_nonneg (sqrt_nonneg _) (sqrt_nonneg _)))
    (add_nonneg (mul_nonneg (sqrt_nonneg _) ha) (mul_nonneg (sqrt_nonneg _) ha))).mpr
  rw [← add_mul, mul_pow, sq_sqrt (by norm_num : (0:ℝ) ≤ 1/2), add_sq,
      sq_sqrt ht, sq_sqrt (sub_nonneg.mpr hu)]
  ring

theorem isolate {u : Finset I} {p q : I → ℝ} (hp : Law u p) (hq : Law u q)
    (i : I) (hi : i ∈ u) (strong : 1/2 ≤ p i) (weak : q i ≤ 1/2) :
    overlap u p q ≤ cap (p i) := by
  classical
  have h := common_block (u.erase i) p q
    (fun j hj => hp.1 j (mem_of_mem_erase hj))
    (fun j hj => hq.1 j (mem_of_mem_erase hj))
  have a : ∑ j ∈ u.erase i, p j = 1 - p i := by
    rw [eq_sub_iff_add_eq, sum_erase_add _ _ hi, hp.2]
  have b : ∑ j ∈ u.erase i, q j = 1 - q i := by
    rw [eq_sub_iff_add_eq, sum_erase_add _ _ hi, hq.2]
  rw [a,b] at h
  have hu := single_le_sum hp.1 hi
  rw [hp.2] at hu
  have d := binary_bound strong hu (hq.1 i hi) weak
  have e : overlap (u.erase i) p q + √(p i) * √(q i) = overlap u p q :=
    sum_erase_add _ _ hi
  linarith only [d,h,e]

/-- Each level may have a different finite set of events. The included
    levels must isolate the same selected action in both laws. -/
theorem decisive (levels single : Finset L) (included : single ⊆ levels)
    (space : L → Finset I) (p q : L → I → ℝ)
    (hp : ∀ k ∈ levels, Law (space k) (p k))
    (hq : ∀ k ∈ levels, Law (space k) (q k))
    (t z : ℝ) (strong : 1/2 ≤ t)
    (same : ∀ k ∈ single, ∃ i ∈ space k, p k i = t ∧ q k i = z)
    (small : ∑ k ∈ levels, (1 - overlap (space k) (p k) (q k)) <
      single.card * (1 - cap t)) : 1/2 < z := by
  by_contra! hz
  apply (not_le_of_gt small)
  calc
    (single.card : ℝ) * (1 - cap t) = ∑ _ ∈ single, (1 - cap t) := by
      rw [sum_const, nsmul_eq_mul]
    _ ≤ ∑ k ∈ single, (1 - overlap (space k) (p k) (q k)) := by
      apply sum_le_sum
      intro k hk
      obtain ⟨i,hi,hp',hq'⟩ := same k hk
      apply sub_le_sub_left
      rw [← hp']
      exact isolate (hp k (included hk)) (hq k (included hk)) i hi
        (hp'.symm ▸ strong) (hq'.symm ▸ hz)
    _ ≤ ∑ k ∈ levels, (1 - overlap (space k) (p k) (q k)) :=
      sum_le_sum_of_subset_of_nonneg included
        (fun k hk _ => sub_nonneg.mpr (unit_cap (hp k hk) (hq k hk)))

theorem unique {u : Finset I} {q : I → ℝ} (hq : Law u q)
    (i : I) (hi : i ∈ u) (hit : 1/2 < q i) :
    ∀ j ∈ u, j ≠ i → q j < q i := by
  classical
  intro j hj ne
  have h := single_le_sum (f := q) (s := u.erase i)
    (fun k hk => hq.1 k (mem_of_mem_erase hk)) (mem_erase.mpr ⟨ne, hj⟩)
  have w := sum_erase_add _ q hi
  rw [hq.2] at w
  linarith only [hit,h,w]


/-- Remove two addresses from a sum without assuming the remaining space
    is nonempty. -/
theorem two_places {u : Finset I} {i j : I}
    (hi : i ∈ u) (hj : j ∈ u) (different : j ≠ i) (f g : I → ℝ)
    (other : ∀ k ∈ u, k ≠ i → k ≠ j → f k = g k) :
    ∑ k ∈ u, f k = (∑ k ∈ u, g k) - g i - g j + f i + f j := by
  classical
  have hj' : j ∈ u.erase i := mem_erase.mpr ⟨different,hj⟩
  have inner : ∑ k ∈ (u.erase i).erase j, f k = ∑ k ∈ (u.erase i).erase j, g k := by
    apply sum_congr rfl
    intro k hk
    obtain ⟨a,b⟩ := mem_erase.mp hk
    obtain ⟨d,e⟩ := mem_erase.mp b
    exact other k e d a
  linarith only [inner, sum_erase_add _ f hi, sum_erase_add _ g hi,
    sum_erase_add _ f hj', sum_erase_add _ g hj']

/-- A rival-specific bound. On the unit sphere of square-root laws the
    closest point of the wrong half-space lies on its separating plane.
    Orthogonal projection replaces two coordinates by their average. -/
theorem rival {u : Finset I} {p q : I → ℝ} (hp : Law u p) (hq : Law u q)
    {i j : I} (hi : i ∈ u) (hj : j ∈ u) (different : j ≠ i)
    (preferred : p j ≤ p i) (reversed : q i ≤ q j) :
    overlap u p q ≤ √(1 - (√(p i) - √(p j))^2 / 2) := by
  classical
  let m := (√(p i) + √(p j)) / 2
  let x : I → ℝ := fun k => if k = i ∨ k = j then m else √(p k)
  have xi : x i = m := by simp [x]
  have xj : x j = m := by simp [x]
  have same : ∀ k ∈ u, k ≠ i → k ≠ j → x k = √(p k) := by
    intro k _ h1 h2
    simp [x,h1,h2]
  have norm : ∑ k ∈ u, (x k)^2 = 1 - (√(p i) - √(p j))^2 / 2 := by
    rw [two_places hi hj different (fun k => (x k)^2) p
      (fun k hk h1 h2 => by simp only [same k hk h1 h2, sq_sqrt (hp.1 k hk)])]
    rw [hp.2,xi,xj]
    dsimp only [m]
    linarith only [sq_sqrt (hp.1 i hi),sq_sqrt (hp.1 j hj)]
  have other : ∑ k ∈ u, √(q k)^2 = 1 :=
    (sum_congr rfl fun k hk => sq_sqrt (hq.1 k hk)).trans hq.2
  have bound := sum_mul_sq_le_sq_mul_sq u x (fun k => √(q k))
  rw [norm,other,mul_one] at bound
  apply le_trans _ (Real.le_sqrt_of_sq_le bound)
  rw [two_places hi hj different (fun k => x k * √(q k))
    (fun k => √(p k) * √(q k))
    (fun k hk h1 h2 => by simp only [same k hk h1 h2])]
  rw [xi,xj]
  dsimp only [overlap,m]
  linarith only [mul_nonneg
    (sub_nonneg.mpr (Real.sqrt_le_sqrt preferred))
    (sub_nonneg.mpr (Real.sqrt_le_sqrt reversed))]

/-- A single loss comparison can exclude every rival at the complete level
    by using the biggest teacher competitor. It does not require a majority. -/
theorem preferred_path {u : Finset I} {p q : I → ℝ} (hp : Law u p) (hq : Law u q)
    {i : I} (hi : i ∈ u) (c : ℝ) (strong : c ≤ p i)
    (rest : ∀ j ∈ u, j ≠ i → p j ≤ c)
    (close : √(1 - (√(p i) - √c)^2 / 2) < overlap u p q) :
    ∀ j ∈ u, j ≠ i → q j < q i := by
  intro j hj different
  by_contra! wrong
  have r := rest j hj different
  apply not_le_of_gt close
  apply le_trans (rival hp hq hi hj different (le_trans r strong) wrong)
  apply Real.sqrt_le_sqrt
  have h := mul_nonneg
    (sub_nonneg.mpr (Real.sqrt_le_sqrt r))
    (show 0 ≤ 2 * √(p i) - √c - √(p j) by
      linarith only [Real.sqrt_le_sqrt strong, Real.sqrt_le_sqrt r])
  linarith only [h]

/-- For a false decision, there must be some rival in the fibre of
    every coarsening which isolates the desired action. The hypotheses
    express this as the existence of a competing group with at least as
    much student mass. The bound may use a different teacher rival at
    each resolution. -/
theorem cost_of_error (levels single : Finset L) (included : single ⊆ levels)
    (space : L → Finset I) (p q : L → I → ℝ)
    (hp : ∀ k ∈ levels, Law (space k) (p k))
    (hq : ∀ k ∈ levels, Law (space k) (q k))
    (t : ℝ) (c : L → ℝ)
    (isolated : ∀ k ∈ single, ∃ i ∈ space k, p k i = t ∧ c k ≤ t ∧
      (∀ j ∈ space k, j ≠ i → p k j ≤ c k) ∧
      (∃ j ∈ space k, j ≠ i ∧ q k i ≤ q k j)) :
    ∑ k ∈ single, (1 - √(1 - (√t - √(c k))^2 / 2)) ≤
      ∑ k ∈ levels, (1 - overlap (space k) (p k) (q k)) := by
  apply le_trans _ (sum_le_sum_of_subset_of_nonneg included
    (fun k hk _ => sub_nonneg.mpr (unit_cap (hp k hk) (hq k hk))))
  apply sum_le_sum
  intro k hk
  obtain ⟨i,hi,h,cap',rest,j,hj,diff,off⟩ := isolated k hk
  apply sub_le_sub_left
  rw [← h]
  apply le_of_not_gt
  intro close
  exact not_lt_of_ge off
    (preferred_path (hp k (included hk)) (hq k (included hk))
      hi (c k) (h.symm ▸ cap') rest close j hj diff)

/-- A rival at the original level has no smaller mass after pooling.
    A singleton fibre on the other side makes this a group error. -/
theorem grouped_error [DecidableEq G] {u : Finset I} {q : I → ℝ} (hq : Law u q)
    (tag : I → G) {i j : I} (hi : i ∈ u) (hj : j ∈ u) (different : j ≠ i)
    (single : ∀ k ∈ u, tag k = tag i → k = i) (error : q i ≤ q j) :
    tag j ≠ tag i ∧
    (∑ k ∈ u with tag k = tag i, q k) ≤ (∑ k ∈ u with tag k = tag j, q k) := by
  refine ⟨fun e => different (single j hj e), ?_⟩
  have eq : u.filter (fun k => tag k = tag i) = {i} := by
    ext k
    simp only [mem_filter,mem_singleton]
    exact ⟨fun h => single k h.1 h.2, fun h => h.symm ▸ And.intro hi rfl⟩
  rw [eq,sum_singleton]
  exact le_trans error (single_le_sum
    (fun k hk => hq.1 k (mem_filter.mp hk).1) (mem_filter.mpr ⟨hj,rfl⟩))

/-- Splitting a coarse event pays exactly one nonnegative increment.
    A uniform average over the four levels downweights late distinctions. -/
theorem four_levels (a b c d : ℝ) :
    ((1-a) + (1-b) + (1-c) + (1-d)) / 4 =
      (1-a) + (3/4)*(a-b) + (1/2)*(b-c) + (1/4)*(c-d) := by
  ring

def walk (next : List I → I) : ℕ → List I → List I
  | 0, _ => []
  | n+1, h => next h :: walk next n (h ++ [next h])

def admitted (next : List I → I) : List I → List I → Prop
  | _, [] => True
  | h, i :: rest => next h = i ∧ admitted next (h ++ [i]) rest

/-- These histories are the supervised prefixes, including the prediction of
    the terminal event. Only the free trajectory occurs on the left. -/
theorem follow (next : List I → I) (h answer : List I)
    (ok : admitted next h answer) : walk next answer.length h = answer := by
  induction answer generalizing h with
  | nil => rfl
  | cons x xs ih =>
    change next h = x ∧ admitted next (h ++ [x]) xs at ok
    rw [List.length_cons,walk,ok.1,ih _ ok.2]

end EquiSymbol.InkPrediction
