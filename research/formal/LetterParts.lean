import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Fix one hidden vector of the line reader. Divide every legal frame
probability by the blank probability. This eliminates the normalizer.
A vertex represents either a base or a complete mark class. Put the base
score minus the blank score on the left and the negative mark score on
the right. Every observed log ratio is a potential difference.
-/
namespace EquiSymbol.LetterParts

noncomputable section

open Real

variable {V B M : Type}

def potential (u : B → ℝ) (v : M → ℝ) (blank : ℝ) : B ⊕ M → ℝ
  | .inl b => u b - blank
  | .inr m => -v m

def gap (f : V → ℝ) (a b : V) : ℝ := f a - f b

theorem from_law (u : B → ℝ) (v : M → ℝ) (blank z : ℝ) (hz : 0 < z)
    (b : B) (m : M) :
    log (exp (u b + v m) / z) - log (exp blank / z) =
      gap (potential u v blank) (.inl b) (.inr m) := by
  rw [log_div (exp_pos _).ne' hz.ne', log_div (exp_pos _).ne' hz.ne',
      log_exp, log_exp]
  simp only [gap, potential]
  ring

theorem every_potential (f : B ⊕ M → ℝ) :
    ∃ u v, potential u v 0 = f := by
  refine ⟨fun b => f (.inl b), fun m => -f (.inr m), ?_⟩
  funext p
  cases p <;> simp [potential]

/-- Steps may follow a known score in either direction. -/
inductive Walk (E : V → V → Prop) : V → V → ℕ → Prop
  | here (x : V) : Walk E x x 0
  | next {x y z : V} {n : ℕ} (prior : Walk E x y n) (edge : E y z ∨ E z y) :
      Walk E x z (n + 1)

def bounded (E : V → V → Prop) (u v : V → ℝ) (δ : ℝ) : Prop :=
  ∀ x y, E x y → |gap u x y - gap v x y| ≤ δ

theorem propagation {E : V → V → Prop} {u v : V → ℝ} {δ : ℝ}
    {x y : V} {n : ℕ} (path : Walk E x y n) (localBound : bounded E u v δ) :
    |gap u x y - gap v x y| ≤ (n : ℝ) * δ := by
  induction path with
  | here => simp [gap]
  | @next y z n _ edge ih =>
    have step : |gap u y z - gap v y z| ≤ δ := by
      rcases edge with h|h
      · exact localBound y z h
      · rw [show gap u y z - gap v y z = -(gap u z y - gap v z y) by
               unfold gap
               ring, abs_neg]
        exact localBound z y h
    rw [show gap u x z - gap v x z =
        (gap u x y - gap v x y) + (gap u y z - gap v y z) by unfold gap; ring]
    refine le_trans (abs_add _ _) ?_
    rw [Nat.cast_succ, add_mul, one_mul]
    exact add_le_add ih step

def determined (E : V → V → Prop) (x y : V) : Prop :=
  ∀ f g : V → ℝ, (∀ a b, E a b → gap f a b = gap g a b) → gap f x y = gap g x y

theorem exactly_when_connected (E : V → V → Prop) (x y : V) :
    determined E x y ↔ ∃ n, Walk E x y n := by
  classical
  constructor
  · intro fixed
    by_contra h
    let reachable (z : V) := ∃ n, Walk E x z n
    let f (z : V) : ℝ := if reachable z then 1 else 0
    have near : ∀ a b, E a b → gap f a b = gap (fun _ => 0) a b := by
      intro a b edge
      have eq : reachable a ↔ reachable b := by
        constructor
        · rintro ⟨n, p⟩
          exact ⟨n+1, .next p (.inl edge)⟩
        · rintro ⟨n, p⟩
          exact ⟨n+1, .next p (.inr edge)⟩
      simp only [gap, f, eq, sub_self]
    have start : reachable x := ⟨0, .here x⟩
    have stop : ¬ reachable y := h
    have bad := fixed f (fun _ => 0) near
    simp [gap, f, start, stop] at bad
  · rintro ⟨n,path⟩ f g agreed
    have h : bounded E f g 0 := by
      intro a b edge
      simp [agreed a b edge]
    have bound := propagation path h
    rw [mul_zero] at bound
    exact sub_eq_zero.mp (abs_nonpos_iff.mp bound)

def edges (known : B → M → Prop) : B ⊕ M → B ⊕ M → Prop
  | .inl b, .inr m => known b m
  | _, _ => False

theorem rectangle (f : B ⊕ M → ℝ) (b j : B) (m k : M) :
    gap f (.inl b) (.inr m) = gap f (.inl b) (.inr k) -
      gap f (.inl j) (.inr k) + gap f (.inl j) (.inr m) := by
  unfold gap
  ring

theorem three_sides {known : B → M → Prop} {f g : B ⊕ M → ℝ} {δ : ℝ}
    {b j : B} {m k : M} (p : known b k) (q : known j k) (r : known j m)
    (h : bounded (edges known) f g δ) :
    |gap f (.inl b) (.inr m) - gap g (.inl b) (.inr m)| ≤ 3 * δ := by
  have first : Walk (edges known) (.inl b) (.inr k) 1 := .next (.here _) (Or.inl p)
  have second : Walk (edges known) (.inl b) (.inl j) 2 := .next first (Or.inr q)
  have path : Walk (edges known) (.inl b) (.inr m) 3 := .next second (Or.inl r)
  simpa using propagation path h

/-- Even with every other legal pair given, the constant three is sharp. -/
theorem sharp {known : B → M → Prop} {δ : ℝ} (d : 0 ≤ δ)
    (b : B) (m : M) (absent : ¬known b m) :
    ∃ f g, bounded (edges known) f g δ ∧
      |gap f (.inl b) (.inr m) - gap g (.inl b) (.inr m)| = 3 * δ := by
  classical
  let f : B ⊕ M → ℝ := Sum.elim (fun x => if x = b then 3 * δ else δ)
      (fun y => if y = m then 0 else 2 * δ)
  refine ⟨f, fun _ => 0, ?_, ?_⟩
  · intro x y h
    cases x <;> cases y <;> simp [edges] at h
    rename_i i j
    by_cases bi : i = b <;> by_cases mj : j = m
    · exact (absent (by simpa [bi, mj] using h)).elim
    all_goals
      simp [gap, f, bi, mj, abs_le]
      try constructor
    all_goals linarith
  · simp [gap, f, abs_of_nonneg (show 0 ≤ 3 * δ by linarith)]

end
end EquiSymbol.LetterParts
