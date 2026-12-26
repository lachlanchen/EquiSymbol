import Mathlib.Data.Nat.Find

/-! Ordered, lossless address windows under a finite display budget.
Costs are integer numerators. Empty pieces allow the use of fewer windows. -/

namespace EquiSymbol.ReadingWindows

structure Box where
  l : ℕ
  t : ℕ
  r : ℕ
  b : ℕ

def Inside (a b : Box) : Prop := b.l ≤ a.l ∧ b.t ≤ a.t ∧ a.r ≤ b.r ∧ a.b ≤ b.b

def unite (a b : Box) : Box :=
  ⟨min a.l b.l, min a.t b.t, max a.r b.r, max a.b b.b⟩

theorem inside_merge (a b : Box) : Inside a (unite a b) ∧ Inside b (unite a b) := by
  unfold Inside unite
  dsimp
  omega

theorem merge_bounded (a b f : Box) (ha : Inside a f) (hb : Inside b f) :
    Inside (unite a b) f := by
  unfold Inside at ha hb ⊢
  dsimp [unite]
  omega

def need (w h : ℕ) (a : Box) := max (w*h) (max ((a.r-a.l)*h) ((a.b-a.t)*w))

theorem nested_cost (w h : ℕ) (a b : Box) (sub : Inside a b) : need w h a ≤ need w h b := by
  unfold Inside at sub
  have hw : (a.r - a.l)*h ≤ (b.r - b.l)*h := Nat.mul_le_mul_right h (by omega)
  have hh : (a.b - a.t)*w ≤ (b.b - b.t)*w := Nat.mul_le_mul_right w (by omega)
  unfold need
  omega

-- Minimal enclosing rectangles of ordered subintervals need no assumption
-- of sorted x- or y-coordinates. The order can run down vertical columns.
def Tight (n : ℕ) (mark : ℕ → Box) (frame : ℕ → ℕ → Box) :=
  ∀ i j, i < j → j ≤ n → (∀ t, i ≤ t → t < j → Inside (mark t) (frame i j)) ∧
    (∀ b, (∀ t, i ≤ t → t < j → Inside (mark t) b) → Inside (frame i j) b)

def Hereditary (n : ℕ) (c : ℕ → ℕ → ℕ) :=
  ∀ i j p q, i ≤ p → p < q → q ≤ j → j ≤ n → c p q ≤ c i j

theorem tight_inherits (w h n : ℕ) (mark : ℕ → Box) (frame : ℕ → ℕ → Box)
    (t : Tight n mark frame) :
    Hereditary n (fun i j => need w h (frame i j)) := by
  intro i j p q hi hq hj hn
  apply nested_cost
  apply (t p q hq (by omega)).2
  intro a ha hb
  exact (t i j (by omega) hn).1 a (by omega) (by omega)

variable (c : ℕ → ℕ → ℕ) (n b : ℕ)

-- The singleton search domain includes the empty piece at the current end.
def jump (i : ℕ) := Nat.findGreatest (fun j => i ≤ j ∧ (i = j ∨ c i j ≤ b)) n

def reach : ℕ → ℕ
  | 0 => 0
  | k + 1 => jump c n b (reach k)

inductive Path : ℕ → ℕ → Prop
  | start : Path 0 0
  | step {k i j : ℕ} : Path k i → i ≤ j → j ≤ n → (i = j ∨ c i j ≤ b) → Path (k+1) j

theorem bound (k : ℕ) : reach c n b k ≤ n := by
  cases k with
  | zero => exact Nat.zero_le n
  | succ k => exact Nat.findGreatest_le _

theorem stays (i : ℕ) (hi : i ≤ n) :
    i ≤ jump c n b i ∧ (i = jump c n b i ∨ c i (jump c n b i) ≤ b) := by
  unfold jump
  exact Nat.findGreatest_spec (P := fun j => i ≤ j ∧ (i = j ∨ c i j ≤ b)) hi ⟨le_rfl, Or.inl rfl⟩

theorem attainable (k : ℕ) : Path c n b k (reach c n b k) := by
  induction k with
  | zero => exact .start
  | succ k ih =>
    have step := stays c n b _ (bound c n b k)
    exact .step ih step.1 (bound c n b (k+1)) step.2

theorem dominates (mono : Hereditary n c) {k j : ℕ} (path : Path c n b k j) :
    j ≤ reach c n b k := by
  induction path with
  | start => exact le_rfl
  | @step k i j _ before endOK fits ih =>
    rw [reach]
    rcases le_or_gt j (reach c n b k) with within | later
    · exact le_trans within (stays c n b _ (bound c n b k)).1
    · have price : c i j ≤ b := fits.resolve_left (by omega)
      unfold jump
      apply Nat.le_findGreatest endOK
      exact ⟨le_of_lt later, Or.inr (le_trans (mono i j _ _ ih later le_rfl endOK) price)⟩

theorem feasible (mono : Hereditary n c) (k : ℕ) :
    Path c n b k n ↔ reach c n b k = n := by
  constructor
  · intro path
    exact le_antisymm (bound c n b k) (dominates c n b mono path)
  · intro h
    simpa only [h] using attainable c n b k

theorem raise_budget (a : ℕ) (h : b ≤ a) {k j : ℕ} (p : Path c n b k j) :
    Path c n a k j := by
  induction p with
  | start => exact .start
  | step _ hi hj hg ih => exact .step ih hi hj (hg.imp_right fun f => le_trans f h)

-- The two reach tests are sufficient even if the final display subdivides a
-- legal group. They certify a lower bound against *every* ordered partition.
theorem minimax (mono : Hereditary n c) (k : ℕ) (yes : reach c n b k = n)
    (no : reach c n (b-1) k < n) :
    Path c n b k n ∧ ∀ a, Path c n a k n → b ≤ a := by
  refine ⟨(feasible c n b mono k).mpr yes, ?_⟩
  intro a p
  by_contra failed
  have high := raise_budget c n a (b-1) (by omega) p
  have full := (feasible c n (b-1) mono k).mp high
  omega

end EquiSymbol.ReadingWindows
