import Mathlib.Data.List.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# Decisions at fixed visible sites

Work in integer log-score units. An isolated cell has zero incident
edges, an end cell one and an interior cell two. Each edge is bounded
independently of every other cell. Unknown and non-grid sites separate
blocks and are not variables of the model.
-/

namespace ReadingChain

variable {Site Mark : Type}

structure Local (Site Mark : Type) where
  first : Site → Mark
  cost : Site → Mark → ℤ
  budget : Site → ℤ
  score : (Site → Mark) → ℤ
  /-- Contribution at a site from its incident edges, each counted once. -/
  incident : (Site → Mark) → Site → ℤ
  /-- Replacing the chosen mark by the original local winner is feasible. -/
  restore : (Site → Mark) → Site → (Site → Mark)
  zero : ∀ i, cost i (first i) = 0
  limit : ∀ x i, incident x i ≤ budget i
  positive : ∀ x i, 0 ≤ incident x i
  fixed : ∀ x i, restore x i i = first i
  /-- Terms away from the site cancel. -/
  cancel : ∀ x i, score x - incident x i + cost i (x i) =
    score (restore x i) - incident (restore x i) i + cost i (restore x i i)

def retained (m : Local Site Mark) (x : Site → Mark) : Prop :=
  ∀ i, m.cost i (x i) ≤ m.budget i

/-- No discarded site can belong to a maximum, even one tied for first. -/
theorem keep_maxima (m : Local Site Mark) (x : Site → Mark)
    (best : ∀ y, m.score y ≤ m.score x) : retained m x := by
  intro i
  have h := m.cancel x i
  rw [m.fixed, m.zero] at h
  linarith only [h, m.limit x i, m.positive (m.restore x i) i, best (m.restore x i)]

/-- Retaining ties lets a later tie convention choose from the same set. -/
theorem preserve_maxima (m : Local Site Mark)
    (exists_best : ∃ z, ∀ y, m.score y ≤ m.score z) (x : Site → Mark) :
    (∀ y, m.score y ≤ m.score x) ↔
    retained m x ∧ ∀ y, retained m y → m.score y ≤ m.score x := by
  constructor
  · intro h
    exact ⟨keep_maxima m x h, fun y _ => h y⟩
  · intro h y
    obtain ⟨z,hz⟩ := exists_best
    exact le_trans (hz y) (h.2 z (keep_maxima m z hz))

theorem two_edges {left right upper : ℤ} (a : left ≤ upper) (b : right ≤ upper) :
    left + right ≤ 2 * upper := by linarith

/-- A rectangle in row and column space contains the safe set. -/
theorem axes {a b t : ℤ} (na : 0 ≤ a) (nb : 0 ≤ b) (h : a + b ≤ t) :
    a ≤ t ∧ b ≤ t := by constructor <;> linarith

/-- All remaining path scores end at some admissible mark. The current
boundary suffices for the next transition. Values include negative costs. -/
def Best (valid : Mark → ℤ → Prop) (v : Mark → ℤ) : Prop :=
  ∀ i, valid i (v i) ∧ ∀ a, valid i a → a ≤ v i

def extend {A B : Type} (valid : A → ℤ → Prop) (gain : A → B → ℤ) (j : B) (x : ℤ) : Prop :=
  ∃ i a, valid i a ∧ x = a + gain i j

theorem start (v : Mark → ℤ) : Best (fun i a => a = v i) v :=
  fun _ => ⟨rfl, fun _ h => le_of_eq h⟩

/-- This step works for different surviving alphabets at every site.
It certifies both the returned backpointer and domination over all paths. -/
theorem transition {A B : Type} (valid : A → ℤ → Prop) (v : A → ℤ)
    (gain : A → B → ℤ) (back : B → A) (h : Best valid v)
    (choose : ∀ i j, v i + gain i j ≤ v (back j) + gain (back j) j) :
    Best (extend valid gain) (fun j => v (back j) + gain (back j) j) := by
  intro j
  constructor
  · exact ⟨back j, v (back j), (h _).1, rfl⟩
  · intro x hx
    obtain ⟨i,a,ha,rfl⟩ := hx
    exact le_trans (add_le_add_right ((h i).2 a ha) (gain i j)) (choose i j)

/-- The maximum at the last site is an attainable whole-chain maximum. -/
theorem finish (valid : Mark → ℤ → Prop) (v : Mark → ℤ)
    (h : Best valid v) (z : Mark) (choose : ∀ i, v i ≤ v z) :
    valid z (v z) ∧ ∀ i x, valid i x → x ≤ v z :=
  ⟨(h z).1, fun i x hx => le_trans ((h i).2 x hx) (choose i)⟩

/-- Multiplying the score by N+1 prioritizes even one unit ahead of any
number of edits on a length N block. -/
theorem priority {score other n e f : ℤ} (hn : 0 ≤ n) (he : e ≤ n)
    (hf : 0 ≤ f) (h : other < score) :
    other * (n + 1) - f < score * (n + 1) - e := by
  have h1 : other + 1 ≤ score := by omega
  have h2 : 0 ≤ n + 1 := by linarith
  linarith [mul_le_mul_of_nonneg_right h1 h2]

theorem tie {score e f n : ℤ} :
    score * (n + 1) - f ≤ score * (n + 1) - e ↔ e ≤ f := by
  constructor <;> intro h <;> linarith

/-- Beyond the largest edge bonus a predecessor cannot tie for first. -/
theorem uncompetitive (u best bonus upper : ℤ)
    (bound : bonus ≤ upper) (gap : u + upper < best) :
    u + bonus < best := by linarith

/-- An exact sparse maximum consists of the old maximum plus the
comparisons against positive increments. Both conditions are necessary,
including when the old maximizer itself has a positive increment. -/
theorem sparse (s b : Mark → ℤ) (p : Mark)
    (top : ∀ j, s j ≤ s p) (pos : 0 ≤ b p) (x : ℤ) :
    (∀ j, s j + b j ≤ x) ↔ s p ≤ x ∧ (∀ j, 0 < b j → s j + b j ≤ x) := by
  constructor
  · intro h
    exact ⟨by linarith only [pos, h p], fun j _ => h j⟩
  · rintro ⟨h, k⟩ j
    by_cases hp : 0 < b j
    · exact k j hp
    · linarith only [hp, h, top j]

end ReadingChain
