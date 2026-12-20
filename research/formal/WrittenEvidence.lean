import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Page alignment under a joint log and visual prediction score.
At each resolution an unrestricted readout must use the mean cell law.
A refinement gains exactly the between-group divergence. Nothing requires
the page features to identify individual locations.
-/
noncomputable section
namespace EquiSymbol.Readout

open Real Finset

variable {A I D G : Type} [Fintype A] [Fintype I] [Fintype D] [Fintype G]

def law (p : I → ℝ) : Prop := (∀ i, 0 ≤ p i) ∧ (∑ i, p i) = 1

/-- Finite log loss on the nonzero target cells. -/
def covers (t p : I → ℝ) : Prop := ∀ i, 0 < t i → 0 < p i

def avg (w : A → ℝ) (y : A → ℝ) := ∑ a, w a * y a

def pool (w : A → ℝ) (t : A → I → ℝ) (i : I) := avg w fun a => t a i

def location (t p : I → ℝ) := ∑ i, t i * (log (t i) - log (p i))

def feature (f : I → D → ℝ) (p : I → ℝ) (j : D) := avg p fun i => f i j

def visual (f : I → D → ℝ) (t p : I → ℝ) :=
  ∑ j, (feature f t j - feature f p j)^2

def score (f : I → D → ℝ) (r : ℝ) (t p : I → ℝ) :=
  location t p + r * visual f t p

theorem pool_law {w : A → ℝ} {t : A → I → ℝ}
    (hw : law w) (ht : ∀ a, law (t a)) : law (pool w t) := by
  constructor
  · intro i
    exact sum_nonneg fun a _ => mul_nonneg (hw.1 a) ((ht a).1 i)
  · unfold pool avg
    rw [sum_comm]
    simp only [← mul_sum, fun a => (ht a).2, mul_one]
    exact hw.2

theorem pool_covers {w : A → ℝ} {t : A → I → ℝ}
    (hw : law w) (ht : ∀ a, law (t a)) (a : A) (ha : 0 < w a) :
    covers (t a) (pool w t) := by
  intro i hi
  exact lt_of_lt_of_le (mul_pos ha hi)
    (single_le_sum (f := fun b => w b * t b i)
      (fun b _ => mul_nonneg (hw.1 b) ((ht b).1 i)) (mem_univ a))

theorem strict_cell {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y)
    (dom : 0 < x → 0 < y) (hne : x ≠ y) :
    x - y < x * (log x - log y) := by
  rcases hx.eq_or_lt with h | h
  · have pos : 0 < y := hy.lt_of_ne (by simpa [← h] using hne)
    rw [← h, zero_mul]
    linarith
  · have k := dom h
    have u : y/x ≠ 1 := fun e => hne ((div_eq_one_iff_eq h.ne').mp e).symm
    have z := mul_lt_mul_of_pos_left (log_lt_sub_one_of_pos (div_pos k h) u) h
    rw [log_div k.ne' h.ne', mul_sub x (_ / _), mul_div_cancel₀ _ h.ne'] at z
    linarith

theorem location_positive {t p : I → ℝ}
    (ht : law t) (hp : law p) (h : covers t p) (ne : t ≠ p) :
    0 < location t p := by
  have one : ∃ i, t i ≠ p i := by
    by_contra absent
    exact ne (funext fun i => by_contra fun e => absent ⟨i,e⟩)
  obtain ⟨j,hj⟩ := one
  have lt : (∑ i, (t i - p i)) < location t p := by
    apply sum_lt_sum
    · intro i _
      by_cases eq : t i = p i
      · simp [eq]
      · exact (strict_cell (ht.1 i) (hp.1 i) (h i) eq).le
    · exact ⟨j,mem_univ _,strict_cell (ht.1 j) (hp.1 j) (h j) hj⟩
  rwa [sum_sub_distrib, ht.2, hp.2, sub_self] at lt

theorem self_score (f : I → D → ℝ) (r : ℝ) (p : I → ℝ) :
    score f r p p = 0 := by
  simp [score, location, visual]

theorem positive (f : I → D → ℝ) {r : ℝ} (hr : 0 ≤ r)
    {t p : I → ℝ} (ht : law t) (hp : law p) (h : covers t p) (ne : t ≠ p) :
    0 < score f r t p := by
  exact add_pos_of_pos_of_nonneg (location_positive ht hp h ne)
    (mul_nonneg hr (sum_nonneg fun _ _ => sq_nonneg _))

omit [Fintype D] in
theorem features_commute (w : A → ℝ) (t : A → I → ℝ) (f : I → D → ℝ) (j : D) :
    feature f (pool w t) j = avg w (fun a => feature f (t a) j) := by
  unfold feature pool avg
  simp only [sum_mul, mul_sum, mul_assoc]
  exact sum_comm

theorem log_identity (w : A → ℝ) (t : A → I → ℝ) (p : I → ℝ) :
    avg w (fun a => location (t a) p) =
    avg w (fun a => location (t a) (pool w t)) + location (pool w t) p := by
  unfold location pool avg
  simp only [mul_sum]
  rw [sum_comm, sum_comm (s := (univ : Finset A)), ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  rw [sum_mul, ← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

theorem square_identity {w : A → ℝ} (hw : law w) (z : A → ℝ) (p : ℝ) :
    avg w (fun a => (z a - p)^2) =
    avg w (fun a => (z a - avg w z)^2) + (avg w z - p)^2 := by
  let m := avg w z
  calc
    _ = ∑ a, (w a * (z a - m)^2 +
          (w a * z a) * (2 * (m - p)) + w a * (p^2 - m^2)) :=
        sum_congr rfl fun _ _ => by ring
    _ = _ := by
      rw [sum_add_distrib, sum_add_distrib, ← sum_mul, ← sum_mul, hw.2]
      change avg w (fun a => (z a - m)^2) + m * (2 * (m - p)) + 1 * (p^2 - m^2) =
        avg w (fun a => (z a - m)^2) + (m - p)^2
      ring

theorem visual_identity {w : A → ℝ} (hw : law w) (t : A → I → ℝ)
    (f : I → D → ℝ) (p : I → ℝ) :
    avg w (fun a => visual f (t a) p) =
    avg w (fun a => visual f (t a) (pool w t)) + visual f (pool w t) p := by
  unfold visual
  simp only [features_commute, avg, mul_sum]
  rw [sum_comm, sum_comm (s := (univ : Finset A)), ← sum_add_distrib]
  exact sum_congr rfl fun j _ =>
    square_identity hw (fun a => feature f (t a) j) (feature f p j)

def risk (w : A → ℝ) (t : A → I → ℝ) (f : I → D → ℝ) (r : ℝ) (p : I → ℝ) :=
  avg w fun a => score f r (t a) p

theorem parts (w : A → ℝ) (t : A → I → ℝ) (f : I → D → ℝ) (r : ℝ) (p : I → ℝ) :
    risk w t f r p =
    avg w (fun a => location (t a) p) + r * avg w (fun a => visual f (t a) p) := by
  unfold risk score avg
  simp only [mul_add, sum_add_distrib, mul_sum]
  congr 1
  exact sum_congr rfl fun _ _ => by ring

theorem excess {w : A → ℝ} (hw : law w) (t : A → I → ℝ)
    (f : I → D → ℝ) (r : ℝ) (p : I → ℝ) :
    risk w t f r p = risk w t f r (pool w t) + score f r (pool w t) p := by
  rw [parts, parts, log_identity w t p, visual_identity hw t f p]
  unfold score
  ring

/-- Label leakage is not needed to state the bound. Every prediction that is
the same for this whole group pays the excess on the right. -/
theorem unique_optimum {w : A → ℝ} (hw : law w) {t : A → I → ℝ}
    (ht : ∀ a, law (t a)) (f : I → D → ℝ) {r : ℝ} (hr : 0 ≤ r)
    {p : I → ℝ} (hp : law p) (dom : covers (pool w t) p) (ne : pool w t ≠ p) :
    risk w t f r (pool w t) < risk w t f r p := by
  rw [excess hw t f r p]
  exact lt_add_of_pos_right _ (positive f hr (pool_law hw ht) hp dom ne)

theorem refinement (v : G → ℝ) {w : G → A → ℝ} (hw : ∀ g, law (w g))
    (t : G → A → I → ℝ) (f : I → D → ℝ) (r : ℝ) (p : I → ℝ) :
    avg v (fun g => risk (w g) (t g) f r p) =
    avg v (fun g => risk (w g) (t g) f r (pool (w g) (t g))) +
    avg v (fun g => score f r (pool (w g) (t g)) p) := by
  unfold avg
  rw [← sum_add_distrib]
  apply sum_congr rfl
  intro g _
  dsimp only
  rw [excess (hw g) (t g) f r p, mul_add]

/-- Positive group weights and normalized cells. The shared distribution
suffers strict excess exactly when some refined group differs from it. -/
theorem gain_iff {v : G → ℝ} (hv : law v) (pos : ∀ g, 0 < v g)
    {w : G → A → ℝ} (hw : ∀ g, law (w g)) {t : G → A → I → ℝ}
    (ht : ∀ g a, law (t g a)) (f : I → D → ℝ) {r : ℝ} (hr : 0 ≤ r) :
    let m := fun g => pool (w g) (t g)
    let p := pool v m
    avg v (fun g => risk (w g) (t g) f r (m g)) <
    avg v (fun g => risk (w g) (t g) f r p) ↔ ∃ g, m g ≠ p := by
  intro m p
  have good : ∀ g, law (m g) := fun g => pool_law (hw g) (ht g)
  have hp : law p := pool_law hv good
  have dom : ∀ g, covers (m g) p := fun g => pool_covers hv good g (pos g)
  constructor
  · intro better
    by_contra none
    have eq : ∀ g, m g = p := fun g => by_contra fun ne => none ⟨g,ne⟩
    simp only [eq, lt_self_iff_false] at better
  · rintro ⟨g,diff⟩
    apply sum_lt_sum
    · intro k _
      by_cases h : m k = p
      · simp only [h, le_refl]
      · exact mul_le_mul_of_nonneg_left
          (unique_optimum (hw k) (ht k) f hr hp (dom k) h).le (hv.1 k)
    · exact ⟨g,mem_univ g,mul_lt_mul_of_pos_left
        (unique_optimum (hw g) (ht g) f hr hp (dom g) diff) (pos g)⟩

end EquiSymbol.Readout
