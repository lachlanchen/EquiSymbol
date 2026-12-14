import Mathlib.Data.Real.Archimedean
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Linarith

/-! One full turn per cell. The observations are representatives modulo one,
sampled in reading order. No assumptions of statistical independence. -/
namespace EquiSymbol.ColumnPhase

noncomputable def principal (x : ℝ) : ℝ := x - (⌊x + 1/2⌋ : ℤ)
noncomputable def integral (a : ℕ → ℝ) (n : ℕ) : ℝ :=
  ∑ i ∈ Finset.range n, principal (a (i+1) - a i)

theorem unalias (x : ℝ) (z : ℤ) (lo : -(1/2) ≤ x) (hi : x < 1/2) :
    principal (x + z) = x := by
  have h : ⌊x + z + 1/2⌋ = z := Int.floor_eq_iff.mpr ⟨by linarith, by linarith⟩
  unfold principal
  rw [h]
  linarith

theorem one_step (a b u v e : ℝ) (z w : ℤ)
    (u0 : |u| ≤ e) (v0 : |v| ≤ e) (order : a ≤ b) (margin : b - a + 2*e < 1/2) :
    principal ((b + v + w) - (a + u + z)) = (b + v) - (a + u) := by
  have split : b + v + w - (a + u + z) = b + v - (a + u) + ((w-z : ℤ) : ℝ) := by
    rw [Int.cast_sub]
    linarith
  rw [split]
  rcases abs_le.mp u0 with ⟨ha,hb⟩
  rcases abs_le.mp v0 with ⟨hc,hd⟩
  exact unalias _ _ (by linarith) (by linarith)

variable {a p d : ℕ → ℝ} {z : ℕ → ℤ} {e : ℝ} {n : ℕ}

/-- With enough samples per turn, only the two endpoint errors survive. -/
theorem telescope
    (observe : ∀ i ≤ n, a i = p i + d i + z i)
    (bound : ∀ i ≤ n, |d i| ≤ e) (ordered : ∀ i < n, p i ≤ p (i+1))
    (margin : ∀ i < n, p (i+1) - p i + 2*e < 1/2) :
    integral a n = (p n + d n) - (p 0 + d 0) := by
  unfold integral
  refine (Finset.sum_congr (s₂ := Finset.range n)
    (g := fun i => (p (i+1) + d (i+1)) - (p i + d i)) rfl ?_).trans ?_
  · intro i hi
    have h := Finset.mem_range.mp hi
    rw [observe i h.le, observe (i+1) h]
    exact one_step _ _ _ _ _ _ _ (bound _ h.le) (bound _ h) (ordered i h) (margin i h)
  · exact Finset.sum_range_sub (fun i => p i + d i) n

theorem uniform_prefix
    (observe : ∀ i ≤ n, a i = p i + d i + z i)
    (bound : ∀ i ≤ n, |d i| ≤ e) (ordered : ∀ i < n, p i ≤ p (i+1))
    (margin : ∀ i < n, p (i+1) - p i + 2*e < 1/2)
    (k : ℕ) (hk : k ≤ n) : |integral a k - (p k - p 0)| ≤ 2*e := by
  rw [telescope (z := z) (p := p) (d := d) (e := e)
      (fun i h => observe i (h.trans hk)) (fun i h => bound i (h.trans hk))
      (fun i h => ordered i (h.trans_le hk)) (fun i h => margin i (h.trans_le hk))]
  rcases abs_le.mp (bound k hk) with ⟨hx,hy⟩
  rcases abs_le.mp (bound 0 (Nat.zero_le _)) with ⟨hu,hv⟩
  exact abs_le.mpr ⟨by linarith,by linarith⟩

theorem correct_count (N : ℤ)
    (observe : ∀ i ≤ n, a i = p i + d i + z i)
    (bound : ∀ i ≤ n, |d i| ≤ e) (ordered : ∀ i < n, p i ≤ p (i+1))
    (margin : ∀ i < n, p (i+1) - p i + 2*e < 1/2)
    (small : e < 1/4) (total : p n - p 0 = N) :
    ⌊integral a n + 1/2⌋ = N := by
  rcases abs_le.mp (uniform_prefix observe bound ordered margin n le_rfl) with ⟨hx,hy⟩
  exact Int.floor_eq_iff.mpr ⟨by linarith, by linarith⟩

theorem half_turn_alias : principal (1/2) = -(1/2) := by
  have h : ⌊(1:ℝ)/2 + 1/2⌋ = 1 := Int.floor_eq_iff.mpr ⟨by rw [Int.cast_one]; linarith, by rw [Int.cast_one]; linarith⟩
  unfold principal
  rw [h, Int.cast_one]
  linarith

/-- If the inverse map is K-Lipschitz across the edge, samples bracketing the
estimated crossing bound its displacement up to one additional sample. -/
theorem bracket (x y c r left right L δ h : ℝ) (step : y-x ≤ h) (l : x ≤ r) (u : r ≤ y)
    (first : left ≤ 0) (next : 0 ≤ right)
    (lower : x - c ≤ L * left + δ) (upper : c - y ≤ δ - L * right) (k : 0 ≤ L) :
    |r - c| ≤ h + δ := by
  have hl := mul_nonpos_of_nonneg_of_nonpos k first
  have hr := mul_nonneg k next
  exact abs_le.mpr ⟨by linarith,by linarith⟩

/-- Even constant additive errors can accumulate for ordinary density quadrature. -/
theorem uniform_rate_drift (f : ℕ → ℝ) (bias : ℝ) (k : ℕ) :
    (∑ i ∈ Finset.range k, (f i + bias)) - (∑ i ∈ Finset.range k, f i) = k*bias := by
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_range,nsmul_eq_mul]
  linarith

end EquiSymbol.ColumnPhase
