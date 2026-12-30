import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-!
A language action contributes an entire strip to the visual answer. The
event distinguishing actions is a visible onset, including a stop or a
space followed by one mark. Put actions outside this partition into one
extra class with visual mass zero. Unrepresented classes also have zero
*allocated* mass. The remaining fraction reuses the language law.
-/
noncomputable section
namespace EquiSymbol.FirstMark

open Finset Real

variable {T C : Type} [Fintype T] [Fintype C] [DecidableEq C]

def mass (g : T → C) (q : T → ℝ) (c : C) :=
  ∑ t, if g t = c then q t else 0

def factor (g : T → C) (q v : C → ℝ) (t : T) :=
  (1 - ∑ c, v c) + v (g t) / q (g t)

def liftLaw (g : T → C) (q : T → ℝ) (v : C → ℝ) (t : T) :=
  q t * factor g (mass g q) v t

/-- Regroup a token expectation by onset, allowing empty classes. -/
theorem grouped (g : T → C) (q : T → ℝ) (f : C → ℝ) :
    ∑ t, q t * f (g t) = ∑ c, mass g q c * f c := by
  simp only [mass, sum_mul]
  rw [sum_comm (s := (univ : Finset C))]
  simp [ite_mul]

theorem total (g : T → C) (q : T → ℝ) :
    ∑ c, mass g q c = ∑ t, q t := by
  simpa using (grouped g q (fun _ => 1)).symm

/-- The class marginal is the assigned visual mass plus its share of the reserve. -/
theorem marginal (g : T → C) (q : T → ℝ) (v : C → ℝ)
    (supported : ∀ c, mass g q c = 0 → v c = 0) (c : C) :
    mass g (liftLaw g q v) c = (1 - ∑ d, v d) * mass g q c + v c := by
  calc
    _ = mass g q c * ((1 - ∑ d, v d) + v c / mass g q c) := by
      simp only [mass, sum_mul]
      apply sum_congr rfl
      intro t _
      by_cases h : g t = c <;> simp [h, liftLaw, factor, mass]
    _ = _ := by
      by_cases h : mass g q c = 0
      · simp [h, supported c h]
      · field_simp


theorem normalized (g : T → C) (q : T → ℝ) (v : C → ℝ)
    (hq : ∑ t, q t = 1) (supported : ∀ c, mass g q c = 0 → v c = 0) :
    ∑ t, liftLaw g q v t = 1 := by
  rw [← total g]
  simp_rw [marginal g q v supported]
  rw [sum_add_distrib, ← mul_sum, total, hq]
  ring

theorem positive (g : T → C) (q : T → ℝ) (v : C → ℝ)
    (hq : ∀ t, 0 < q t) (hv : ∀ c, 0 ≤ v c) (reserve : ∑ c, v c < 1)
    (t : T) : 0 < liftLaw g q v t := by
  have h : 0 ≤ mass g q (g t) :=
    sum_nonneg (fun i _ => ite_nonneg (hq i).le le_rfl)
  exact mul_pos (hq t) (add_pos_of_pos_of_nonneg (sub_pos.mpr reserve)
    (div_nonneg (hv _) h))

/-- The conditional distribution of spellings within one class is unchanged. -/
theorem within_class (g : T → C) (q : T → ℝ) (v : C → ℝ) {a b : T}
    (h : g a = g b) : liftLaw g q v a * q b = liftLaw g q v b * q a := by
  simp only [liftLaw, factor, h]
  ring

def divergence (x q : T → ℝ) := ∑ t, x t * (log (x t) - log (q t))

/-- For any other law with the same new onset marginals, the extra cost
    to the language law is exactly its divergence from the lift. -/
theorem least_change_identity (g : T → C) (q v' x : T → ℝ) (f : C → ℝ)
    (hq : ∀ t, 0 < q t) (hp : ∀ t, 0 < v' t)
    (structured : ∀ t, v' t = q t * f (g t))
    (matched : ∀ c, mass g x c = mass g v' c) :
    divergence x q = divergence x v' + divergence v' q := by
  have ratio (t : T) : log (v' t) - log (q t) = log (f (g t)) := by
    have n : f (g t) ≠ 0 := by
      intro h
      exact (hp t).ne' (by rw [structured t,h,mul_zero])
    rw [structured t, log_mul (hq t).ne' n]
    ring
  have expand (y : T → ℝ) : divergence y q =
      divergence y v' + ∑ c, mass g y c * log (f c) := by
    rw [← grouped g y (fun c => log (f c))]
    unfold divergence
    rw [← sum_add_distrib]
    apply sum_congr rfl
    intro t _
    dsimp only
    rw [← ratio t]
    ring
  rw [expand x,expand v']
  simp_rw [matched]
  simp [divergence]

theorem nonnegative (x p : T → ℝ)
    (hx : ∀ t, 0 ≤ x t) (hp : ∀ t, 0 < p t)
    (mx : ∑ t, x t = 1) (mp : ∑ t, p t = 1) : 0 ≤ divergence x p := by
  have h (t : T) : x t - p t ≤ x t * (log (x t) - log (p t)) := by
    rcases (hx t).eq_or_lt with z | pos
    · simp [← z, (hp t).le]
    have a := log_le_sub_one_of_pos (div_pos (hp t) pos)
    rw [log_div (hp t).ne' pos.ne'] at a
    have b := mul_le_mul_of_nonneg_left a pos.le
    rw [mul_sub (x t) (_ / _) 1, mul_div_cancel₀ _ pos.ne'] at b
    linarith
  have u := sum_le_sum (s := univ) (fun t _ => h t)
  rwa [sum_sub_distrib,mx,mp,sub_self] at u

/-- The implemented multiplicative correction is a KL minimizer among
    all competing laws with these revised class probabilities, including
    competitors assigning zero to some language actions. -/
theorem least_change (g : T → C) (q : T → ℝ) (v : C → ℝ) (x : T → ℝ)
    (hq : ∀ t, 0 < q t) (hv : ∀ c, 0 ≤ v c) (reserve : ∑ c, v c < 1)
    (nq : ∑ t, q t = 1) (supported : ∀ c, mass g q c = 0 → v c = 0)
    (hx : ∀ t, 0 ≤ x t) (matched : ∀ c, mass g x c = mass g (liftLaw g q v) c) :
    divergence (liftLaw g q v) q ≤ divergence x q := by
  have ny := normalized g q v nq supported
  have nx : ∑ t, x t = 1 := by
    rw [← total g]
    simp_rw [matched]
    rw [total,ny]
  have hy := positive g q v hq hv reserve
  rw [least_change_identity g q _ x (factor id (mass g q) v)
    hq hy (fun _ => rfl) matched]
  exact le_add_of_nonneg_left (nonnegative x _ hx hy nx ny)


/-- Prefix masses x,y include their initial weights. No positivity of
    the second expert is required, even on the selected path. -/
def mixed (x y : ℝ) : List (ℝ × ℝ) → ℝ
  | [] => 1
  | (a,b) :: t => ((x*a + y*b)/(x+y)) * mixed (x*a) (y*b) t

theorem path (x y : ℝ) (t : List (ℝ × ℝ))
    (hx : 0 < x) (hy : 0 ≤ y)
    (ok : ∀ z ∈ t, 0 < z.1 ∧ 0 ≤ z.2) :
    (x+y) * mixed x y t =
        x * (t.map Prod.fst).prod + y * (t.map Prod.snd).prod := by
  induction t generalizing x y with
  | nil => simp [mixed]
  | cons z t ih =>
    obtain ⟨a,b⟩ := z
    obtain ⟨ha,hb⟩ := ok (a,b) (List.mem_cons_self _ _)
    have step := ih (x*a) (y*b) (mul_pos hx ha) (mul_nonneg hy hb)
      (fun z hz => ok z (List.mem_cons_of_mem _ hz))
    have n := (add_pos_of_pos_of_nonneg hx hy).ne'
    rw [mixed, ← mul_assoc, mul_div_cancel₀ _ n, step]
    simp [mul_assoc]

/-- Grouping different token histories that paint the same stopped
    packet costs at most the same one bit as a particular history. -/
theorem aliases {I : Type} (S : Finset I) (t : I → List (ℝ × ℝ))
    (ok : ∀ i ∈ S, ∀ z ∈ t i, 0 < z.1 ∧ 0 ≤ z.2) :
    2 * ∑ i ∈ S, mixed 1 1 (t i) =
        (∑ i ∈ S, ((t i).map Prod.fst).prod) +
        (∑ i ∈ S, ((t i).map Prod.snd).prod) := by
  rw [mul_sum, ← sum_add_distrib]
  apply sum_congr rfl
  intro i hi
  simpa [one_add_one_eq_two] using path 1 1 (t i) one_pos zero_le_one (ok i hi)

theorem one_bit {m a b : ℝ} (ha : 0 < a) (hb : 0 ≤ b) (mix : 2*m = a+b) :
    -log m ≤ -log a + log 2 := by
  have h : 0 < m := by linarith
  have z := log_le_log ha (show a ≤ 2*m by linarith)
  rw [log_mul (by linarith) h.ne'] at z
  linarith

end EquiSymbol.FirstMark
