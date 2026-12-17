import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.Dimension.Finite
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Which optical information can be discarded before the question arrives?

K indexes the real visual alphabet, D the channels in its first moment.
The decoder can be arbitrary, even discontinuous. The lower bound is for
a fixed linear measurement of the class probabilities. It does not assume
that every probability vector arises in a particular trained camera.
-/

noncomputable section
namespace EquiSymbol.ReadingProgram

open Finset
variable {K D : Type} [Fintype K]

def law (p : K → ℝ) : Prop := (∀ k, 0 ≤ p k) ∧ ∑ k, p k = 1

def mean (v : K → D → ℝ) (p : K → ℝ) (d : D) : ℝ :=
  ∑ k, p k * v k d

def distance (p q : K → ℝ) : ℝ := ∑ k, |p k - q k|

def affine (v : K → D → ℝ) (k : K) : Option D → ℝ
  | none => 1
  | some j => v k j

/-- A direction along which normalization and all measured channels stay fixed. -/
theorem invisible [Fintype D] (v : K → D → ℝ)
    (h : Fintype.card D + 1 < Fintype.card K) :
    ∃ c : K → ℝ, (∑ k, c k) = 0 ∧ mean v c = 0 ∧ ∃ i, c i ≠ 0 := by
  classical
  have dep : ¬ LinearIndependent ℝ (affine v) := by
    intro hi
    apply not_le.mpr h
    simpa only [FiniteDimensional.finrank_pi, Fintype.card_option]
      using hi.fintype_card_le_finrank
  rw [Fintype.linearIndependent_iff] at dep
  obtain ⟨c, nc⟩ := not_forall.mp dep
  obtain ⟨flat, ne⟩ := _root_.not_imp.mp nc
  refine ⟨c, ?_, ?_, not_forall.mp ne⟩
  · simpa [Finset.sum_apply,affine] using congrFun flat none
  · funext d
    simpa [mean,Finset.sum_apply,affine] using congrFun flat (some d)

theorem scale_law (p : K → ℝ) (s : ℝ) (nonneg : ∀ i, 0 ≤ p i) (pos : 0 < s)
    (mass : ∑ i, p i = s) : law (fun k => p k / s) := by
  refine ⟨fun k => div_nonneg (nonneg k) pos.le, ?_⟩
  rw [← sum_div, mass, div_self pos.ne']

/-- Two incompatible readings can have exactly the same visual vector.
Their supports are disjoint and their L1 distance is the maximum possible. -/
theorem collision [Fintype D] (v : K → D → ℝ)
    (h : Fintype.card D + 1 < Fintype.card K) :
    ∃ p q : K → ℝ, law p ∧ law q ∧ mean v p = mean v q ∧
      (∀ k, p k = 0 ∨ q k = 0) ∧ distance p q = 2 := by
  classical
  obtain ⟨c, norm, zero, i, ne⟩ := invisible v h
  let a := fun k => max (c k) 0
  let b := fun k => max (-c k) 0
  have ha (k : K) : 0 ≤ a k := le_max_right _ _
  have hb (k : K) : 0 ≤ b k := le_max_right _ _
  have split (k : K) : c k = a k - b k := by
    dsimp [a,b]
    rcases le_total (c k) 0 with l|r
    · rw [max_eq_right l,max_eq_left (neg_nonneg.mpr l)]
      ring
    · rw [max_eq_left r,max_eq_right (neg_nonpos.mpr r), sub_zero]
  let s := ∑ k, a k
  have eq : ∑ k, b k = s := by
    have hh : ∑ k, (a k - b k) = 0 := by simpa only [← split] using norm
    rw [sum_sub_distrib] at hh
    exact (sub_eq_zero.mp hh).symm
  have pos : 0 < s := by
    rcases lt_or_gt_of_ne ne with l|r
    · rw [← eq]
      exact sum_pos' (fun k _ => hb k) ⟨i,mem_univ _,lt_of_lt_of_le (neg_pos.mpr l) (le_max_left _ _)⟩
    · exact sum_pos' (fun k _ => ha k) ⟨i,mem_univ _,lt_of_lt_of_le r (le_max_left _ _)⟩
  let p := fun k => a k / s
  let q := fun k => b k / s
  have hp : law p := scale_law a s ha pos rfl
  have hq : law q := scale_law b s hb pos eq
  have apart (k : K) : p k = 0 ∨ q k = 0 := by
    rcases le_total (c k) 0 with l|r
    · left; simp [p,a,max_eq_right l]
    · right; simp [q,b,max_eq_right (neg_nonpos.mpr r)]
  refine ⟨p, q, hp, hq, ?_, apart, ?_⟩
  · funext d
    have hz : ∑ k, c k * v k d = 0 := congrFun zero d
    have term (k : K) : p k * v k d - q k * v k d = c k * v k d / s := by
      rw [split k]
      dsimp only [p,q]
      ring
    apply sub_eq_zero.mp
    unfold mean
    simp_rw [← sum_sub_distrib, term, ← sum_div, hz, zero_div]
  · have sep (k : K) : |p k - q k| = p k + q k := by
      rcases apart k with l|r
      · rw [l, zero_sub, abs_neg, abs_of_nonneg (hq.1 k), zero_add]
      · rw [r, sub_zero, abs_of_nonneg (hp.1 k), add_zero]
    unfold distance
    simp_rw [sep, sum_add_distrib, hp.2, hq.2]
    norm_num

theorem triangle (p q z : K → ℝ) : distance p q ≤ distance p z + distance q z := by
  unfold distance
  rw [← sum_add_distrib]
  apply sum_le_sum
  intro k _
  rw [abs_sub_comm (q k)]
  exact abs_sub_le _ _ _

/-- Nonlinear post-processing also fails. A query-specific decoder,
when asked once per sign, is an arbitrary vector-valued decoder. -/
theorem risk [Fintype D] (v : K → D → ℝ)
    (h : Fintype.card D + 1 < Fintype.card K) (decode : (D → ℝ) → K → ℝ) :
    ∃ p, law p ∧ 1 ≤ distance p (decode (mean v p)) := by
  obtain ⟨p,q,hp,hq,same,_,far⟩ := collision v h
  have tri := triangle p q (decode (mean v q))
  rw [far] at tri
  by_cases hq' : 1 ≤ distance q (decode (mean v q))
  · exact ⟨q,hq,hq'⟩
  refine ⟨p,hp,?_⟩
  rw [same]
  linarith

def focused [DecidableEq K] (a : K) (p : K → ℝ) (k : K) : ℝ :=
  p k / 4 + (if k = a then 1/2 else 0) + (1/4) / (Fintype.card K : ℝ)

theorem atom_le (p : K → ℝ) (hp : law p) (k : K) : p k ≤ 1 := by
  simpa only [hp.2] using single_le_sum (s := univ) (f := p) (fun j _ => hp.1 j) (mem_univ k)

theorem focused_law [DecidableEq K] (a : K) (p : K → ℝ) (hp : law p) :
    law (focused a p) ∧ (∀ k, 0 < focused a p k) ∧
    (∀ k, k ≠ a → focused a p k < focused a p a) := by
  have pos : 0 < (Fintype.card K : ℝ) := by
    exact_mod_cast (Fintype.card_pos_iff.mpr ⟨a⟩)
  have ht (k : K) : 0 < focused a p k := by
    have h1 := hp.1 k
    have h2 : 0 < (1/4 : ℝ) / (Fintype.card K : ℝ) := div_pos (by norm_num) pos
    unfold focused
    split <;> linarith
  refine ⟨⟨fun k => (ht k).le, ?_⟩, ht, ?_⟩
  · unfold focused
    rw [sum_add_distrib,sum_add_distrib,← sum_div, hp.2]
    simp only [sum_const,card_univ,nsmul_eq_mul,Fintype.sum_ite_eq']
    rw [mul_div_cancel₀ _ pos.ne']
    norm_num
  · intro k hk
    simp only [focused, if_neg hk, if_true]
    linarith [hp.1 a,atom_le p hp k]

/-- Keep the same most likely sign AND its probability, and require every sign
to have strictly positive mass. Even then the posterior mean does not answer
all later queries. One quarter of the distribution can be completely different. -/
theorem same_top [Fintype D] [DecidableEq K] (v : K → D → ℝ) (a : K)
    (h : Fintype.card D + 2 < Fintype.card K) :
    ∃ p q : K → ℝ, law p ∧ law q ∧ (∀ k, 0 < p k ∧ 0 < q k) ∧
      p a = q a ∧ (∀ k, k ≠ a → p k < p a ∧ q k < q a) ∧
      mean v p = mean v q ∧ distance p q = 1/2 := by
  let extra : K → Option D → ℝ := fun i d =>
    match d with
    | none => if i = a then 1 else 0
    | some t => v i t
  have card : Fintype.card (Option D) + 1 < Fintype.card K := by
    rw [Fintype.card_option]
    exact h
  obtain ⟨p,q,hp,hq,eq,_,far⟩ := collision extra card
  have ha : p a = q a := by
    simpa [mean,extra] using congrFun eq none
  obtain ⟨up, sp, tp⟩ := focused_law a p hp
  obtain ⟨uq, sq, tq⟩ := focused_law a q hq
  refine ⟨focused a p,focused a q,up,uq,fun k => ⟨sp k,sq k⟩,?_,
    fun k ne => ⟨tp k ne,tq k ne⟩,?_,?_⟩
  · simp [focused,ha]
  · funext d
    have fixed : ∑ i, p i * v i d = ∑ i, q i * v i d := congrFun eq (some d)
    have mul (t x : ℝ) : t / 4 * x = t * x / 4 := by ring
    unfold mean focused
    simp_rw [add_mul,mul,sum_add_distrib,← sum_div, fixed]
  · have coord (k : K) : |focused a p k - focused a q k| = |p k - q k| / 4 := by
      simp only [focused, add_sub_add_right_eq_sub,← sub_div, abs_div, abs_of_pos (show (0:ℝ)<4 by norm_num)]
    simp only [distance] at far ⊢
    simp_rw [coord, ← sum_div, far]
    norm_num

/-- A pad and slice implementation is safe under every index map
exactly when it is the same independent operation at each position.
This applies after projection and before contextual language attention. -/
theorem independent_iff {X Y : Type}
    (compute : (I : Type) → (I → X) → I → Y) :
    (∀ (I J : Type) (g : I → J) (x : J → X),
      compute I (x ∘ g) = (compute J x) ∘ g) ↔
    (∃ f : X → Y, ∀ (I : Type) (x : I → X) (i : I), compute I x i = f (x i)) := by
  constructor
  · intro h
    refine ⟨fun x => compute Unit (fun _ => x) (), ?_⟩
    intro I x i
    exact (congrFun (h Unit I (fun _ => i) x) ()).symm
  · rintro ⟨f,h⟩ I J g x
    funext i
    exact (h I (x ∘ g) i).trans (h J x (g i)).symm

/-- The lower bound for a single measurement plus the top label and mass
when the query may concern any other member of the visual alphabet. -/
theorem risk_with_top [Fintype D] [DecidableEq K] (v : K → D → ℝ) (a : K)
    (h : Fintype.card D + 2 < Fintype.card K)
    (decode : (D → ℝ) → K → ℝ → K → ℝ) :
    ∃ p, law p ∧ (∀ k, 0 < p k) ∧ (∀ k, k ≠ a → p k < p a) ∧
      1/4 ≤ distance p (decode (mean v p) a (p a)) := by
  obtain ⟨p,q,hp,hq,pos,peak,order,same,far⟩ := same_top v a h
  have tri := triangle p q (decode (mean v q) a (q a))
  rw [far] at tri
  by_cases hq' : 1/4 ≤ distance q (decode (mean v q) a (q a))
  · exact ⟨q,hq,fun k => (pos k).2, fun k hk => (order k hk).2,hq'⟩
  refine ⟨p,hp,fun k => (pos k).1, fun k hk => (order k hk).1,?_⟩
  rw [same,peak]
  linarith

omit [Fintype K] in
/-- The unabridged optical law is normalized within one row. Ask only for
the entries the question uses. Different query positions can name one sign.
Output includes the row summary, which may contain a deterministic tie break. -/
theorem slice {X Y I J Q R : Type}
    (reduce : X → Y × (K → ℝ))
    (x : I → X) (pad : J → X) (index : I → J) (rows : pad ∘ index = x)
    (ask : Q → K) (slots : R → K) (whereQ : Q → R) (cols : slots ∘ whereQ = ask) :
    (fun i => ((reduce (pad (index i))).1, fun q => (reduce (pad (index i))).2 (slots (whereQ q)))) =
    (fun i => ((reduce (x i)).1, fun q => (reduce (x i)).2 (ask q))) := by
  rw [← rows,← cols]
  rfl

end EquiSymbol.ReadingProgram
