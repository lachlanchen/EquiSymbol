import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Identifiability of printed content scores with an unrestricted additive
location effect. Each quadruple is indexed by physical position.
The two sheets present ABCD, DABC. Inputs are unrounded scores.
-/

noncomputable section

namespace EquiSymbol.ReadingCycle

structure Four where
  a : ℝ
  b : ℝ
  c : ℝ
  d : ℝ

def avg (u : Four) := (u.a + u.b + u.c + u.d) / 4

def shift (u : Four) (z : ℝ) : Four :=
  ⟨u.a+z, u.b+z, u.c+z, u.d+z⟩

def center (u : Four) := shift u (-avg u)

def prev (u : Four) : Four := ⟨u.d,u.a,u.b,u.c⟩

def observe (u b : Four) (z : ℝ) : Four :=
  ⟨u.a+b.a+z,u.b+b.b+z,u.c+b.c+z,u.d+b.d+z⟩

def sub (x y : Four) : Four :=
  ⟨x.a-y.a,x.b-y.b,x.c-y.c,x.d-y.d⟩

def cumulative (x : Four) : Four :=
  ⟨x.a,x.a+x.b,x.a+x.b+x.c,x.a+x.b+x.c+x.d⟩

def recover (x y : Four) := center (cumulative (center (sub x y)))

/-- For *any* two sheets, the fitted scores explain the entire centered
difference. A small training residual cannot validate the additive model. -/
theorem saturated (x y : Four) :
    sub (recover x y) (prev (recover x y)) = center (sub x y) := by
  simp only [recover, center, shift, avg, sub, prev, cumulative, Four.mk.injEq]
  exact ⟨by ring, by ring, by ring, by ring⟩

/-- The inferred content contrasts are exact, independently of the
additive location intercept and of both arbitrary answer normalizers. -/
theorem recover_exact (u b : Four) (r s : ℝ) :
    recover (observe u b r) (observe (prev u) b s) = center u := by
  simp only [recover, center, shift, avg, sub, observe, prev, cumulative, Four.mk.injEq]
  exact ⟨by ring, by ring, by ring, by ring⟩

theorem identified (u b v f : Four) (r s p q : ℝ)
    (h : observe u b r = observe v f p)
    (k : observe (prev u) b s = observe (prev v) f q) :
    center u = center v := by
  rw [← recover_exact u b r s, h, k, recover_exact]

/-- The signed inverse of one edge difference on a four-cycle. -/
def site (a b c d : ℝ) := (3*a - 3*b - c + d) / 8

theorem coordinates (x y : Four) :
    let z := sub x y
    recover x y = ⟨site z.a z.b z.c z.d, site z.b z.c z.d z.a,
                    site z.c z.d z.a z.b, site z.d z.a z.b z.c⟩ := by
  simp only [recover,center,shift,avg,sub,cumulative,site,Four.mk.injEq]
  exact ⟨by ring, by ring, by ring, by ring⟩

theorem stability (a b c d i j k l ε : ℝ)
    (ha : |a-i| ≤ ε) (hb : |b-j| ≤ ε) (hc : |c-k| ≤ ε) (hd : |d-l| ≤ ε) :
    |site a b c d - site i j k l| ≤ ε := by
  simp only [abs_le,site] at *
  constructor <;> linarith

theorem sharp (ε : ℝ) :
    site ε (-ε) (-ε) ε - site 0 0 0 0 = ε := by
  unfold site
  ring

theorem robust_order (x y a b ε : ℝ) (hi : |x-a| ≤ ε)
    (hj : |y-b| ≤ ε) (gap : 2*ε < a-b) : y < x := by
  rw [abs_le] at hi hj
  linarith

/-- If the second page instead rotates by two, contrasts between the
two components can be moved arbitrarily into the location intercept. -/
theorem disconnected :
    ∃ u b v f : Four, observe u b 0 = observe v f 0 ∧
      observe (prev (prev u)) b 0 = observe (prev (prev v)) f 0 ∧
      center u ≠ center v := by
  exact ⟨⟨1,0,1,0⟩,⟨0,1,0,1⟩,⟨0,1,0,1⟩,⟨1,0,1,0⟩,
    by norm_num [observe,prev,center,shift,avg]⟩

/-- A change of the letter preference on the second page can reverse an
ordering even if the first page had zero preference and no offset. -/
theorem changing_location :
    ∃ u b f : Four, u.a > u.b ∧
      (recover (observe u b 0) (observe (prev u) f 0)).a <
      (recover (observe u b 0) (observe (prev u) f 0)).b := by
  exact ⟨⟨1,0,0,0⟩,⟨0,0,0,0⟩,⟨0,-4,0,0⟩,
    by norm_num [observe,prev,center,shift,avg,recover,sub,cumulative]⟩

end EquiSymbol.ReadingCycle
