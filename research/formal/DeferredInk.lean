import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Finset.Union
import Mathlib.Data.List.Nodup
import Mathlib.Data.Finset.Basic
import Mathlib.Logic.Function.Basic
import Mathlib.Tactic.Tauto

/-!
# Exact access to a photographic stream

An editor may choose the next crop after seeing any previous original marks.
On a fixed scan the address table and the proposals are already available.
The data behind an address can require several pixels, possibly shared with
other addresses. This module locates the exact set of raw pixels that matter
on one adaptive path and gives a lower bound against *other* reading trees.
-/
namespace DeferredInk
variable {I G P V X : Type}

inductive Dialogue (I G : Type)
  | done
  | ask (index : I) (resume : G → Dialogue I G)

def trace (read : I → G) : Dialogue I G → List (I × G)
  | .done => []
  | .ask i next => (i,read i) :: trace read (next (read i))

variable [DecidableEq P]

def need (area : I → Finset P) (read : I → G) : Dialogue I G → Finset P
  | .done => ∅
  | .ask i next => area i ∪ need area read (next (read i))

def agree (x y : P → V) (ps : Finset P) := ∀ p ∈ ps, x p = y p

theorem join (x y : P → V) (s t : Finset P) :
    agree x y (s ∪ t) ↔ agree x y s ∧ agree x y t := by
  simp only [agree, Finset.mem_union]
  constructor
  · intro h
    exact ⟨fun p a => h p (.inl a), fun p a => h p (.inr a)⟩
  · rintro ⟨a,b⟩ p (h|h)
    · exact a p h
    · exact b p h

/-- Equality on the path chosen on x alone is necessary and sufficient.
No union with alternative paths on y is needed. -/
theorem path (area : I → Finset P) (cut : (P → V) → I → G)
    (exactCut : ∀ x y i, cut x i = cut y i ↔ agree x y (area i))
    (x y : P → V) (q : Dialogue I G) :
    trace (cut x) q = trace (cut y) q ↔ agree x y (need area (cut x) q) := by
  induction q with
  | done => simp [trace, agree, need]
  | ask i next ih =>
    rw [trace, trace, need, join, ← exactCut]
    constructor
    · intro h
      have e := List.cons.inj h
      have hi := congrArg Prod.snd e.1
      change cut x i = cut y i at hi
      refine ⟨hi, (ih (cut x i)).mp ?_⟩
      exact (show trace (cut x) (next (cut x i)) = trace (cut y) (next (cut x i)) by
        have t := e.2
        rw [← hi] at t
        exact t)
    · rintro ⟨hi, h⟩
      rw [← hi, (ih (cut x i)).mpr h]

theorem cached (area : I → Finset P) (cut : (P → V) → I → G)
    (exactCut : ∀ x y i, cut x i = cut y i ↔ agree x y (area i))
    (x : P → V) (q : Dialogue I G) (kept : Finset P)
    (h : need area (cut x) q ⊆ kept) (fill : P → V) :
    trace (cut x) q = trace (cut (fun p => if p ∈ kept then x p else fill p)) q := by
  apply (path area cut exactCut _ _ _).mpr
  intro p hp
  exact (if_pos (h hp)).symm

omit [DecidableEq P] in
theorem singleton (x y : P → V) (p : P) :
    x p = y p ↔ agree x y {p} := by simp [agree]

/-- A different tree may change address order and ignore repeated reads.
If it reports the same crops on all independent rasters then its queried
pixels contain the target footprint on this raster. -/
theorem necessary (area : I → Finset P) (cut : (P → V) → I → G)
    (exactCut : ∀ x y i, cut x i = cut y i ↔ agree x y (area i))
    (vary : ∀ v : V, ∃ w, v ≠ w) (q : Dialogue I G) (other : Dialogue P V)
    (report : List (P × V) → List (I × G))
    (correct : ∀ z, report (trace z other) = trace (cut z) q) (x : P → V) :
    need area (cut x) q ⊆ need (fun p => {p}) x other := by
  intro p hp
  by_contra missing
  obtain ⟨w,hw⟩ := vary (x p)
  let y := fun i => if i = p then w else x i
  have eq : trace x other = trace y other := by
    apply (path (fun i => {i}) (fun z i => z i) singleton x y other).mpr
    intro i hi
    have d : i ≠ p := fun h => missing (h ▸ hi)
    exact (if_neg d).symm
  have keep : trace (cut x) q = trace (cut y) q := by
    rw [← correct, ← correct, eq]
  have found := (path area cut exactCut x y q).mp keep p hp
  apply hw
  simpa only [y, if_pos rfl] using found

theorem minimum [OrderedAddCommMonoid X]
    (cost : P → X) (nonneg : ∀ p, 0 ≤ cost p)
    (area : I → Finset P) (cut : (P → V) → I → G)
    (exactCut : ∀ x y i, cut x i = cut y i ↔ agree x y (area i))
    (vary : ∀ v : V, ∃ w, v ≠ w) (q : Dialogue I G) (other : Dialogue P V)
    (report : List (P × V) → List (I × G))
    (correct : ∀ z, report (trace z other) = trace (cut z) q) (x : P → V) :
    ∑ p ∈ need area (cut x) q, cost p ≤
      ∑ p ∈ need (fun p => {p}) x other, cost p := by
  apply Finset.sum_le_sum_of_subset_of_nonneg
    (necessary area cut exactCut vary q other report correct x)
  intro p _ _
  exact nonneg p


/-- One possible cache. Charge a new pixel only on first use, including
when one rectangle intersects a later one. -/
noncomputable def loads (area : I → Finset P) (read : I → G) :
    Finset P → Dialogue I G → List P
  | _, .done => []
  | kept, .ask i next =>
    (area i \ kept).toList ++ loads area read (kept ∪ area i) (next (read i))

theorem coverage (area : I → Finset P) (read : I → G)
    (kept : Finset P) (q : Dialogue I G) :
    (loads area read kept q).toFinset = need area read q \ kept := by
  induction q generalizing kept with
  | done => simp [loads,need]
  | ask i next ih =>
    rw [loads, List.toFinset_append, ih, need]
    ext p
    simp only [Finset.mem_union, Finset.mem_sdiff, List.mem_toFinset, Finset.mem_toList]
    tauto

theorem fresh (area : I → Finset P) (read : I → G)
    (kept : Finset P) (q : Dialogue I G) :
    (loads area read kept q).Nodup := by
  induction q generalizing kept with
  | done => simp [loads]
  | ask i next ih =>
    rw [loads, List.nodup_append]
    refine ⟨Finset.nodup_toList _, ih _ _, ?_⟩
    intro p ha hb
    have f := List.mem_toFinset.mpr hb
    rw [coverage] at f
    exact (Finset.mem_sdiff.mp f).2
      (Finset.mem_union.mpr (.inr (Finset.mem_sdiff.mp (Finset.mem_toList.mp ha)).1))

end DeferredInk
