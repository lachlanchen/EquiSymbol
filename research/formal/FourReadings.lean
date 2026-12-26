import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A reader faces two questions about a page and the same questions about
a second page with the two answer spans exchanged. At a common visual
history, its preference for one branch over a second is a real number.
The desired signs are + - / - +. Corrections for question and page alone
do not change the interaction. Its value is the largest possible minimum
signed margin after all such corrections. This is a statement about scores
of branches, not a promise that their shared history is ever reached.
-/

namespace EquiSymbol.FourReadings

noncomputable section

structure Table where
  a : ℝ
  b : ℝ
  c : ℝ
  d : ℝ

def interaction (z : Table) : ℝ := (z.a - z.b - z.c + z.d) / 4

def correct (z : Table) (r s u v : ℝ) : Table :=
  ⟨z.a + r + u, z.b + r + v, z.c + s + u, z.d + s + v⟩

def reaches (z : Table) (t : ℝ) : Prop :=
  t ≤ z.a ∧ t ≤ -z.b ∧ t ≤ -z.c ∧ t ≤ z.d

def strict (z : Table) : Prop :=
  0 < z.a ∧ z.b < 0 ∧ z.c < 0 ∧ 0 < z.d

theorem invariant (z : Table) (r s u v : ℝ) :
    interaction (correct z r s u v) = interaction z := by
  unfold interaction correct
  dsimp only
  ring

theorem margin_bound {z : Table} {t : ℝ} (h : reaches z t) :
    t ≤ interaction z := by
  obtain ⟨ha,hb,hc,hd⟩ := h
  unfold interaction
  linarith

theorem strict_positive {z : Table} (h : strict z) :
    0 < interaction z := by
  obtain ⟨ha,hb,hc,hd⟩ := h
  unfold interaction
  linarith

/-- Eliminate row and column effects, fixing the gauge of the first column. -/
theorem balance (z : Table) :
    ∃ r s u v, correct z r s u v =
      ⟨interaction z, -interaction z, -interaction z, interaction z⟩ := by
  let m := interaction z
  refine ⟨m - z.a, -m - z.c, 0, z.a - z.b - 2*m, ?_⟩
  dsimp [correct, m, interaction]
  congr 1 <;> ring

theorem exact_attainability (z : Table) (t : ℝ) :
    (∃ r s u v, reaches (correct z r s u v) t) ↔ t ≤ interaction z := by
  constructor
  · rintro ⟨r,s,u,v,h⟩
    have e := margin_bound h
    rwa [invariant] at e
  · intro h
    obtain ⟨r,s,u,v,e⟩ := balance z
    refine ⟨r,s,u,v,?_⟩
    rw [e]
    simpa only [reaches, neg_neg, and_self] using h

theorem four_decisions (z : Table) :
    (∃ r s u v, strict (correct z r s u v)) ↔ 0 < interaction z := by
  constructor
  · rintro ⟨r,s,u,v,h⟩
    have e := strict_positive h
    rwa [invariant] at e
  · intro h
    obtain ⟨r,s,u,v,e⟩ := balance z
    refine ⟨r,s,u,v,?_⟩
    rw [e]
    exact ⟨h,neg_neg_of_pos h,neg_neg_of_pos h,h⟩

def shift (z : Table) (t : ℝ) : Table :=
  ⟨z.a + t, z.b - t, z.c - t, z.d + t⟩

def near (x y : Table) (e : ℝ) : Prop :=
  |x.a-y.a| ≤ e ∧ |x.b-y.b| ≤ e ∧ |x.c-y.c| ≤ e ∧ |x.d-y.d| ≤ e

theorem shifted (z : Table) (t : ℝ) :
    interaction (shift z t) = interaction z + t := by
  dsimp [interaction, shift]
  ring

theorem sensitivity (x y : Table) :
    4 * |interaction x - interaction y| ≤
    |x.a-y.a| + |x.b-y.b| + |x.c-y.c| + |x.d-y.d| := by
  have a := le_abs_self (x.a-y.a)
  have b := le_abs_self (x.b-y.b)
  have c := le_abs_self (x.c-y.c)
  have d := le_abs_self (x.d-y.d)
  have na := neg_le_abs (x.a-y.a)
  have nb := neg_le_abs (x.b-y.b)
  have nc := neg_le_abs (x.c-y.c)
  have nd := neg_le_abs (x.d-y.d)
  unfold interaction
  rcases le_total 0 ((x.a-x.b-x.c+x.d)/4 - (y.a-y.b-y.c+y.d)/4) with h|h
  · rw [abs_of_nonneg h]
    linarith
  · rw [abs_of_nonpos h]
    linarith

theorem lipschitz {x y : Table} {e : ℝ} (h : near x y e) :
    |interaction x - interaction y| ≤ e := by
  obtain ⟨ha,hb,hc,hd⟩ := h
  linarith [sensitivity x y]

theorem repair (x : Table) (e t : ℝ) (he : 0 ≤ e) :
    (∃ y, near x y e ∧ ∃ r s u v, reaches (correct y r s u v) t) ↔
      t ≤ interaction x + e := by
  constructor
  · rintro ⟨y,h,g⟩
    have k := (exact_attainability y t).mp g
    have p := (abs_le.mp (lipschitz h)).1
    linarith
  · intro h
    refine ⟨shift x e,?_,(exact_attainability (shift x e) t).mpr ?_⟩
    · dsimp [near, shift]
      simp only [abs_le]
      exact ⟨⟨by linarith,by linarith⟩,⟨by linarith,by linarith⟩,
        ⟨by linarith,by linarith⟩,⟨by linarith,by linarith⟩⟩
    · rwa [shifted]

/-- Encode earliest-address ties in a single exact integer order. -/
def rank (base score address : ℤ) := base * score - address

theorem preserves_strict {n a b i j : ℤ} (hi : 0 ≤ i) (hj : j < n)
    (h : a < b) (hn : 0 < n) :
    rank n a i < rank n b j := by
  have e : a + 1 ≤ b := h
  have f := mul_le_mul_of_nonneg_left e hn.le
  unfold rank
  linarith

theorem rank_order {n a b i j : ℤ} (hi : 0 ≤ i) (hi' : i < n)
    (hj : 0 ≤ j) (hj' : j < n) :
    rank n a i < rank n b j ↔ a < b ∨ (a = b ∧ j < i) := by
  have hn := lt_of_le_of_lt hi hi'
  rcases lt_trichotomy a b with h|h|h
  · exact iff_of_true (preserves_strict hi hj' h hn) (Or.inl h)
  · rw [h]
    simp only [rank, lt_self_iff_false, true_and, false_or, and_self,
      eq_self, sub_lt_sub_iff_left]
  · have f := preserves_strict hj hi' h hn
    exact iff_of_false (not_lt.mpr f.le)
      (fun k => k.elim (not_lt.mpr h.le) (fun s => h.ne' s.1))

end

end EquiSymbol.FourReadings
