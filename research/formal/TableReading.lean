import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

/-!
A call selects a key (possibly the empty action), then a field using the
key it actually selected. The field scores need only be stable for that
one key. The competing scores can be indexed in any order. All assertions
concern strict decisions on real-valued scores.
-/

noncomputable section
namespace EquiSymbol.TableReading
open Finset

variable {K J I : Type}

def Leads (f : K → ℝ) (k : K) : Prop :=
  ∀ i, i ≠ k → f i < f k

def Clear (f : K → ℝ) (k : K) (δ : ℝ) : Prop :=
  ∀ i, i ≠ k → f i + 2*δ < f k

def Close (f : K → ℝ) (g : J → ℝ) (p : K ≃ J) (δ : ℝ) : Prop :=
  ∀ i, f i - δ ≤ g (p i) ∧ g (p i) ≤ f i + δ

theorem unique {f : K → ℝ} {k j : K} (hk : Leads f k) (hj : Leads f j) :
    k = j := by
  by_contra h
  exact lt_asymm (hj k h) (hk j (Ne.symm h))

/-- The target may be renamed. Every competitor must come along. -/
theorem transport {f : K → ℝ} {g : J → ℝ} {p : K ≃ J} {d : ℝ} {k : K}
    (h : Clear f k d) (e : Close f g p d) : Leads g (p k) := by
  intro j hj
  obtain ⟨i,rfl⟩ := p.surjective j
  have hne : i ≠ k := fun hi => hj (congrArg p hi)
  linarith [(e k).1, (e i).2, h i hne]

/-- Under independent coordinate errors the factor two cannot be reduced.
Equality allows a tie, which the reader refuses. -/
theorem robust_iff {f : K → ℝ} {k : K} {d : ℝ} (hd : 0 ≤ d) :
    (∀ g, Close f g (Equiv.refl K) d → Leads g k) ↔ Clear f k d := by
  classical
  constructor
  · intro h i hi
    let g := fun j => if j = k then f j - d else f j + d
    have near : Close f g (Equiv.refl K) d := by
      intro j
      change f j - d ≤ g j ∧ g j ≤ f j + d
      dsimp only [g]
      split <;> constructor <;> linarith
    have z := h g near i hi
    simp only [g, if_neg hi, if_pos rfl] at z
    linarith
  · exact fun h _ e => transport h e

/-- The second assumption is local to one winning key. -/
theorem two_stage {p : K ≃ K} {q : J ≃ J}
    {first next : K → ℝ} {fields other : K → J → ℝ} {k : K} {a : J} {d e : ℝ}
    (hc : Clear first k d) (hf : Clear (fields k) a e)
    (h1 : Close first next p d) (h2 : Close (fields k) (other (p k)) q e) :
    Leads next (p k) ∧ Leads (other (p k)) (q a) :=
  ⟨transport hc h1, transport hf h2⟩

/-- Two keys with identical measured features cannot be strictly separated. -/
theorem tied {x : K → I} {i j : K} (h : i ≠ j) (same : x i = x j) (score : I → ℝ) :
    ¬ Leads (score ∘ x) i := by
  intro v
  have lt := v j (Ne.symm h)
  simp only [Function.comp_apply, same, lt_self_iff_false] at lt

/-- An injective local image code preserves every exact equality. -/
theorem local_code {code : I → K} (h : Function.Injective code) (a b : I) :
    code a = code b ↔ a = b :=
  h.eq_iff

/-- Success mass when conditions have the same observation, and require
distinct answers. Missing output and wrong answers may use the rest. -/
theorem common_input [DecidableEq K] (b : Finset J) (target : J → K)
    (inj : Set.InjOn target ↑b) (p : K → ℝ)
    (bound : ∀ t : Finset K, ∑ x ∈ t, p x ≤ 1) :
    ∑ j ∈ b, p (target j) ≤ 1 := by
  rw [← Finset.sum_image inj]
  exact bound _

/-- For two hypotheses, rejecting mass and errors elsewhere tighten the bound. -/
theorem hidden_heading {a b missing : ℝ} (h : a + b + missing ≤ 1) :
    (a + b) / 2 ≤ (1 - missing) / 2 := by linarith

/-- With unequal incidence, a blind rule may profit from the more common label. -/
theorem uneven {p a b : ℝ} (hn : 0 ≤ p) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (s : a + b ≤ 1) : p*a + (1-p)*b ≤ max p (1-p) := by
  have z : 0 ≤ max p (1-p) := le_trans hn (le_max_left _ _)
  calc
    _ ≤ max p (1-p)*a + max p (1-p)*b :=
      add_le_add (mul_le_mul_of_nonneg_right (le_max_left _ _) ha)
        (mul_le_mul_of_nonneg_right (le_max_right _ _) hb)
    _ = max p (1-p)*(a+b) := (mul_add _ _ _).symm
    _ ≤ _ := mul_le_of_le_one_right z s

end EquiSymbol.TableReading
