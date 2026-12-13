import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Data.Fintype.BigOperators

/-!
The alphabet can be a strict subset of the code domain.
Normalize the columns on the input side before either product.
The results concern exact real operations. Finite precision is checked separately.
-/

noncomputable section
namespace EquiSymbol.Brush
open scoped BigOperators
variable {C F D : Type} [Fintype C] [Fintype F] [Fintype D]

def dot (x y : F → ℝ) : ℝ := ∑ i, x i * y i

def encode (w : C → F → ℝ) (z : C → ℝ) (i : F) : ℝ :=
  ∑ c, w c i * z c

def decode (w : C → F → ℝ) (v : F → ℝ) (c : C) : ℝ := dot (w c) v

def expanded (w : C → F → ℝ) (p : C → D → ℝ) (x : D → ℝ) (i : F) : ℝ :=
  ∑ d, x d * (∑ c, w c i * p c d)

omit [Fintype F] in
theorem defer (w : C → F → ℝ) (p : C → D → ℝ) (x : D → ℝ) :
    expanded w p x = encode w (fun c => dot x (p c)) := by
  funext i
  unfold expanded encode dot
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl (fun _ _ => Finset.sum_congr rfl (fun _ _ => by ring))

theorem before_edit (w : C → F → ℝ) (p : C → D → ℝ) (x : D → ℝ)
    (edit : (F → ℝ) → (F → ℝ)) :
    decode w (edit (expanded w p x)) =
      decode w (edit (encode w (fun c => dot x (p c)))) := by
  rw [defer]

theorem adjoint (w : C → F → ℝ) (z : C → ℝ) (v : F → ℝ) :
    dot (encode w z) v = dot z (decode w v) := by
  unfold decode dot encode
  simp_rw [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl (fun _ _ => Finset.sum_congr rfl (fun _ _ => by ring))

variable [DecidableEq C]

def frame (w : C → F → ℝ) : Prop :=
  ∀ a b, dot (w a) (w b) = if a = b then 1 else 0

theorem reconstruct {w : C → F → ℝ} (hw : frame w) (z : C → ℝ) :
    decode w (encode w z) = z := by
  funext c
  have hh : decode w (encode w z) c = ∑ b, (dot (w c) (w b)) * z b := by
    unfold decode dot encode
    simp_rw [Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl (fun _ _ => Finset.sum_congr rfl (fun _ _ => by ring))
  rw [hh]
  simp [hw _ _,ite_mul]

/-- The field can carry further image information invisible to the class logits.
    The squared norm of that residual is exactly the excess over the least
    possible energy for this change to all class scores. -/
theorem residual {w : C → F → ℝ} (hw : frame w) (v : F → ℝ)
    (z : C → ℝ) (hz : decode w v = z) :
    dot (fun i => v i - encode w z i) (fun i => v i - encode w z i) =
      dot v v - dot z z := by
  have h : dot (fun i => v i - encode w z i) (fun i => v i - encode w z i) =
      dot v v - 2 * dot (encode w z) v + dot (encode w z) (encode w z) := by
    unfold dot
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun _ _ => by ring)
  rw [h, adjoint, hz, adjoint, reconstruct hw]
  ring

theorem least_energy {w : C → F → ℝ} (hw : frame w) (v : F → ℝ)
    (z : C → ℝ) (hz : decode w v = z) :
    dot (encode w z) (encode w z) ≤ dot v v := by
  rw [adjoint,reconstruct hw]
  apply sub_nonneg.mp
  rw [← residual hw v z hz]
  exact Finset.sum_nonneg (fun i _ => mul_self_nonneg _)

omit [Fintype C] in
theorem local_edit {w : C → F → ℝ} (hw : frame w) (v : F → ℝ)
    (t : C) (strength : ℝ) (k : C) :
    decode w (fun i => v i + strength * w t i) k =
      decode w v k + if k = t then strength else 0 := by
  have h : decode w (fun i => v i + strength * w t i) k =
      decode w v k + strength * dot (w k) (w t) := by
    unfold decode dot
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun _ _ => by ring)
  rw [h,hw]
  simp [mul_ite]

omit [Fintype C] in
/-- With normalized feature and prototype and scale 32, a coefficient
    above 64 suffices in exact arithmetic, even at the extreme scores. -/
theorem force_name {w : C → F → ℝ} (hw : frame w) (v : F → ℝ)
    (t : C) (bound : ∀ c, -32 ≤ decode w v c ∧ decode w v c ≤ 32)
    (strength : ℝ) (positive : 64 < strength) (k : C) (different : k ≠ t) :
    decode w (fun i => v i + strength * w t i) k <
      decode w (fun i => v i + strength * w t i) t := by
  rw [local_edit hw,local_edit hw,if_neg different,if_pos rfl]
  linarith [(bound t).1,(bound k).2]

/-- A class-score vector can be encoded together with displaced visual
    content provided that this content has zero readout. The proof makes
    no dimension or injectivity claim about any practical image codec. -/
theorem projection {w : C → F → ℝ} (hw : frame w)
    (z : C → ℝ) (v : F → ℝ) :
    decode w (fun i => encode w z i + (v i - encode w (decode w v) i)) = z := by
  funext c
  have h : decode w (fun i => encode w z i + (v i - encode w (decode w v) i)) c =
      decode w (encode w z) c + (decode w v c - decode w (encode w (decode w v)) c) := by
    unfold decode dot
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun _ _ => by ring)
  rw [h, reconstruct hw,reconstruct hw]
  ring

theorem residual_preserved {w : C → F → ℝ} (hw : frame w)
    (z : C → ℝ) (v : F → ℝ) :
    let u := fun i => encode w z i + (v i - encode w (decode w v) i)
    (fun i => u i - encode w (decode w u) i) =
      (fun i => v i - encode w (decode w v) i) := by
  dsimp only
  rw [projection hw]
  funext i
  ring

end EquiSymbol.Brush
