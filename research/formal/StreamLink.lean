import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
Visual matching across two disjoint sets of drawings. Relation properties
are independent of a trained metric or permanent letter names. Repetitions
of the same physical type occupy multiple positions in each field.
-/

namespace EquiSymbol.PrintLink

variable {Q P : Type}

/-- Admissible candidates include retained exact matches when computing
    margins, but may not replace a retained match. -/
def Link (s : Q → P → ℝ) (ok : Q → P → Prop) (t d : ℝ) (i : Q) (j : P) : Prop :=
  ok i j ∧ t ≤ s i j ∧
  (∀ y, y ≠ j → s i y + d ≤ s i j) ∧
  (∀ x, x ≠ i → s x j + d ≤ s i j)

theorem single_right {s : Q → P → ℝ} {ok : Q → P → Prop} {t d : ℝ} {i : Q}
    {j k : P} (hd : 0 < d) (a : Link s ok t d i j) (b : Link s ok t d i k) :
    j = k := by
  by_contra h
  linarith only [a.2.2.1 k (Ne.symm h), b.2.2.1 j h, hd]

theorem single_left {s : Q → P → ℝ} {ok : Q → P → Prop} {t d : ℝ} {j : P}
    {i k : Q} (hd : 0 < d) (a : Link s ok t d i j) (b : Link s ok t d k j) :
    i = k := by
  by_contra h
  linarith only [a.2.2.2 k (Ne.symm h), b.2.2.2 i h, hd]

/-- A perturbation of size e on each similarity costs e at the threshold
    and at most 2e in either margin. -/
theorem stable {s u : Q → P → ℝ} {ok : Q → P → Prop} {t d e : ℝ}
    {i : Q} {j : P} (a : Link s ok (t + e) (d + 2 * e) i j)
    (b : ∀ x y, s x y - e ≤ u x y ∧ u x y ≤ s x y + e) :
    Link u ok t d i j := by
  refine ⟨a.1, ?_, ?_, ?_⟩
  · linarith only [a.2.1, (b i j).1]
  · intro y hy
    linarith only [a.2.2.1 y hy, (b i j).1, (b i y).2]
  · intro x hx
    linarith only [a.2.2.2 x hx, (b i j).1, (b x j).2]

/-- A sufficient separation condition for full recovery of uncovered
    types. It includes negatives belonging to reserved exact matches. -/
theorem restore {s : Q → P → ℝ} {ok gold : Q → P → Prop} {t d : ℝ}
    (adm : ∀ i j, gold i j → ok i j)
    (row : ∀ i j y, gold i j → gold i y → y = j)
    (col : ∀ i j x, gold i j → gold x j → x = i)
    (pos : ∀ i j, gold i j → t ≤ s i j)
    (neg : ∀ i j, ¬gold i j → s i j < t ∧ s i j + d ≤ t)
    (i : Q) (j : P) : Link s ok t d i j ↔ gold i j := by
  constructor
  · intro h
    by_contra h'
    exact not_lt_of_ge h.2.1 (neg i j h').1
  · intro h
    refine ⟨adm i j h, pos i j h, ?_, ?_⟩
    · intro y hy
      exact le_trans (neg i y (fun g => hy (row i j y h g))).2 (pos i j h)
    · intro x hx
      exact le_trans (neg x j (fun g => hx (col i j x h g))).2 (pos i j h)

/-- If one visible question type needs two different appearances,
    a separated reciprocal rule cannot recover both on its own. -/
theorem two_forms {s : Q → P → ℝ} {ok : Q → P → Prop} {t d : ℝ} {i : Q}
    {j k : P} (hd : 0 < d) (h : j ≠ k) :
    ¬(Link s ok t d i j ∧ Link s ok t d i k) :=
  fun both => h (single_right hd both.1 both.2)

/-- Common aligned runs on finite fields, using explicit boundary checks. -/
def Run (rel : ℕ → ℕ → Prop) (m n i j k : ℕ) : Prop :=
  i + k ≤ m ∧ j + k ≤ n ∧ ∀ a < k, rel (i + a) (j + a)

theorem double (rel : ℕ → ℕ → Prop) (m n i j k : ℕ) :
    Run rel m n i j (k + k) ↔
      Run rel m n i j k ∧ Run rel m n (i + k) (j + k) k := by
  unfold Run
  constructor
  · rintro ⟨x,y,h⟩
    refine ⟨⟨by omega, by omega, fun a ha => h a (by omega)⟩,
            ⟨by omega, by omega, ?_⟩⟩
    intro a ha
    simpa only [Nat.add_assoc] using h (k + a) (by omega)
  · rintro ⟨⟨_,_,h⟩,⟨x,y,g⟩⟩
    refine ⟨by omega, by omega, ?_⟩
    intro a ha
    by_cases e : a < k
    · exact h a e
    · convert g (a - k) (by omega) using 1 <;> omega

theorem monotone {R S : ℕ → ℕ → Prop} (extend : ∀ x y, R x y → S x y)
    {m n i j k : ℕ} (h : Run R m n i j k) : Run S m n i j k :=
  ⟨h.1,h.2.1, fun a ha => extend _ _ (h.2.2 a ha)⟩

/-- Any missing diagonal is witnessed at an actual position in that run. -/
theorem missing {R S : ℕ → ℕ → Prop} {m n i j k : ℕ}
    (h : Run R m n i j k) (g : ¬Run S m n i j k) :
    ∃ a < k, R (i + a) (j + a) ∧ ¬S (i + a) (j + a) := by
  by_contra z
  apply g
  refine ⟨h.1,h.2.1,?_⟩
  intro a ha
  by_contra no
  exact z ⟨a,ha,h.2.2 a ha,no⟩

/-- Recovery of the text relation implies recovery of each projected
    question flag. The analogous passage statement projects on the other axis. -/
theorem flags {R S : ℕ → ℕ → Prop} (same : ∀ x y, R x y ↔ S x y)
    (m n i k : ℕ) :
    (∃ j, Run R m n i j k) ↔ (∃ j, Run S m n i j k) := by
  exact ⟨fun ⟨j,h⟩ => ⟨j,monotone (fun a b => (same a b).1) h⟩,
         fun ⟨j,h⟩ => ⟨j,monotone (fun a b => (same a b).2) h⟩⟩

end EquiSymbol.PrintLink
