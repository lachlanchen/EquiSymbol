import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith

/-!
Page-relative writing. A decision is a physical mark or none (the stop).
A prefix records emitted marks rather than any one view's number sequence.
All results hold for every finite budget, including a natural stop at the
last possible step. No assumption about history-independent logits is used.
-/

noncomputable section
namespace EquiSymbol.PageAlphabet

variable {M D V : Type}

/-- Renumbering is a bijection on the *distinct* page pictures. -/
def address (e : M ≃ D) : Option M ≃ Option D := e.optionCongr

theorem read_write (e : M ≃ D) (a : Option M) :
    (address e).symm (address e a) = a :=
  Equiv.symm_apply_apply _ _

theorem reencode (e g : M ≃ D) (h : List M) :
    (h.map e).map (fun d => g (e.symm d)) = h.map g := by
  simp [List.map_map, Function.comp_def]

/-- A constant row cannot land on the same required mark after a derangement. -/
theorem same_digit_fails (e g : M ≃ D) (h : ∀ m, e m ≠ g m) (d : D) :
    e.symm d ≠ g.symm d := by
  intro q
  apply h (e.symm d)
  rw [e.apply_symm_apply, q, g.apply_symm_apply]

def Best {A : Type} (s : A → ℝ) (winner : A) : Prop :=
  ∀ a, a ≠ winner → s a < s winner

theorem unique {A : Type} {s : A → ℝ} {a b : A} (ha : Best s a) (hb : Best s b) :
    a = b := by
  by_contra h
  exact lt_asymm (hb a h) (ha b (Ne.symm h))

/-- Transfer for a single step, including competition with stop.
    An arbitrary common shift does not enter the bound. -/
theorem margin {A : Type} (s t : A → ℝ) (a : A) (eps shift : ℝ)
    (gap : ∀ b, b ≠ a → s b + 2 * eps < s a)
    (close : ∀ b, |t b - s b - shift| ≤ eps) :
    Best t a := by
  intro b hb
  linarith [(abs_le.mp (close a)).1, (abs_le.mp (close b)).2, gap b hb]

/-- `true` means that the model emitted stop. Exhausting the budget is different. -/
def run (pick : List M → Option M) : ℕ → List M → List M × Bool
  | 0, h => (h, false)
  | n + 1, h => match pick h with
    | none => (h, true)
    | some x => run pick n (h ++ [x])

/-- The certificate needs to hold only at the prefixes actually visited. -/
def along (pick : List M → Option M) (P : List M → Prop) : ℕ → List M → Prop
  | 0, _ => True
  | n + 1, h => P h ∧ match pick h with
    | none => True
    | some x => along pick P n (h ++ [x])

theorem trajectory (s t : List M → Option M) (n : ℕ) (h : List M)
    (ok : along s (fun xs => s xs = t xs) n h) :
    run s n h = run t n h := by
  induction n generalizing h with
  | zero => rfl
  | succ n ih =>
    rw [along] at ok
    have eq : s h = t h := ok.1
    rcases ok with ⟨_, rest⟩
    rw [run, run, ← eq]
    cases x : s h with
    | none => rfl
    | some a =>
      rw [x] at rest
      exact ih _ rest

theorem conditional_transfer (p q : List M → Option M) (s t : List M → Option M → ℝ)
    (bound : List M → ℝ) (n : ℕ) (h : List M)
    (chosen : ∀ xs b, t xs b ≤ t xs (q xs))
    (cert : along p (fun xs =>
      (∀ b, b ≠ p xs → s xs b + 2 * bound xs < s xs (p xs)) ∧
      ∃ c, ∀ b, |t xs b - s xs b - c| ≤ bound xs) n h) :
    run p n h = run q n h := by
  induction n generalizing h with
  | zero => rfl
  | succ n ih =>
    rw [along] at cert
    rcases cert with ⟨⟨gap, c, close⟩, rest⟩
    have eq : p h = q h := by
      by_contra hn
      exact not_lt_of_ge (chosen h (p h))
        (margin (s h) (t h) (p h) (bound h) c gap close (q h) (Ne.symm hn))
    rw [run, run, ← eq]
    cases x : p h with
    | none => rfl
    | some a =>
      rw [x] at rest
      exact ih _ rest

variable [Fintype V]

/-- Scores are pulled back to physical ink *before* taking the sum. -/
def pool (e : V → M ≃ D) (z : V → Option D → ℝ) (a : Option M) : ℝ :=
  ∑ v, z v (address (e v) a)

theorem order_independent (e : V → M ≃ D) (z : V → Option D → ℝ) (g : V ≃ V) :
    pool (e ∘ g) (z ∘ g) = pool e z := by
  funext a
  exact Equiv.sum_comp g (fun v => z v (address (e v) a))

/-- At a fixed prefix each physical row visits each number exactly once.
    Any purely numeric bias therefore contributes one constant to every mark. -/
theorem address_bias [Fintype D] (e : V → M ≃ D)
    (cover : ∀ m, ∃ f : V ≃ D, ∀ v, f v = e v m) (bias : D → ℝ) (m : M) :
    ∑ v, bias (e v m) = ∑ d, bias d := by
  obtain ⟨f,hf⟩ := cover m
  simpa only [hf] using Equiv.sum_comp f bias

theorem decompose [Fintype D] (e : V → M ≃ D)
    (cover : ∀ m, ∃ f : V ≃ D, ∀ v, f v = e v m)
    (z : V → Option D → ℝ) (bias : D → ℝ) (content : M → ℝ) (offset : V → ℝ)
    (sep : ∀ v m, z v (some (e v m)) = content m + bias (e v m) + offset v) (m : M) :
    pool e z (some m) =
      (Fintype.card V : ℝ) * content m + (∑ d, bias d) + (∑ v, offset v) := by
  change (∑ v, z v (some (e v m))) = _
  simp only [sep, Finset.sum_add_distrib, address_bias e cover bias]
  simp

theorem stop_is_separate (e : V → M ≃ D) (z : V → Option D → ℝ) :
    pool e z none = ∑ v, z v none := rfl

/-- Strictly correct signs in each view need no separability assumption. -/
theorem shared_winner [Nonempty V] (e : V → M ≃ D)
    (z : V → Option D → ℝ) (a : Option M)
    (h : ∀ v, Best (z v) (address (e v) a)) :
    Best (pool e z) a := by
  intro b hb
  exact Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun v _ =>
    h v _ (fun eq => hb ((address (e v)).injective eq))

/-- One cycle of page numbers, indexed in an additive group (e.g. ZMod n). -/
def shift {G : Type} [AddCommGroup G] (r : G) : G ≃ G where
  toFun x := x + r
  invFun x := x - r
  left_inv x := add_sub_cancel_right x r
  right_inv x := sub_add_cancel x r

theorem cyclic_coverage {G : Type} [AddCommGroup G] (x : G) :
    ∃ f : G ≃ G, ∀ r : G, f r = shift r x :=
  ⟨shift x, fun r => add_comm r x⟩

/-- The choice function may resolve ties by any *fixed physical* order.
    Every state, including stop and cap, agrees from every starting position. -/
theorem cycle_run {G : Type} [Fintype G] [AddCommGroup G]
    (e : G → M ≃ D) (s : List M → G → Option D → ℝ)
    (choose : (Option M → ℝ) → Option M) (start : G) (limit : ℕ) (h : List M) :
    run (fun xs => choose (pool (e ∘ shift start) (s xs ∘ shift start))) limit h =
      run (fun xs => choose (pool e (s xs))) limit h := by
  have same : (fun xs => choose (pool (e ∘ shift start) (s xs ∘ shift start))) =
      (fun xs => choose (pool e (s xs))) := by
    funext xs
    rw [order_independent e (s xs) (shift start)]
  rw [same]

end EquiSymbol.PageAlphabet
