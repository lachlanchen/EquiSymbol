import Mathlib.Data.Finset.Lattice
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/- Short equal strips inside a single visual request. The coordinates below
   name the start of a strip. Adding the common width minus one converts
   them to the endpoint convention of the implementation. -/
namespace EquiSymbol.PicturedRecurrence

variable {G H : Type}

def Same (x : ℕ → G) (w i j : ℕ) : Prop := ∀ t < w, x (i+t) = x (j+t)

theorem rename (x : ℕ → G) (f : G → H) (hf : Function.Injective f)
    (w i j : ℕ) : Same (f ∘ x) w i j ↔ Same x w i j :=
  ⟨fun h t ht ↦ hf (h t ht),fun h t ht ↦ congrArg f (h t ht)⟩

theorem halves (x : ℕ → G) (w i j : ℕ) :
    Same x (w+w) i j ↔ Same x w i j ∧ Same x w (i+w) (j+w) := by
  constructor
  · intro h
    constructor
    · exact fun t ht ↦ h t (by omega)
    · intro t ht
      simpa only [Nat.add_assoc] using h (w+t) (by omega)
  · rintro ⟨a,b⟩ t ht
    by_cases lt : t < w
    · exact a t lt
    · have eq := b (t-w) (by omega)
      rw [show i+w+(t-w)=i+t by omega, show j+w+(t-w)=j+t by omega] at eq
      exact eq

def Exact (x : ℕ → G) (n w : ℕ) (c : ℕ → ℕ) : Prop :=
  ∀ i j, i+w ≤ n → j+w ≤ n → (c i = c j ↔ Same x w i j)

def pairRank (c : ℕ → ℕ) (w i : ℕ) : ℕ := c i * 4096 + c (i+w)

theorem initial (x : ℕ → G) (n : ℕ) (c : G → ℕ)
    (hc : ∀ i j, i < n → j < n → (c (x i) = c (x j) ↔ x i = x j)) :
    Exact x n 1 (c ∘ x) := by
  intro i j hi hj
  change c (x i) = c (x j) ↔ _
  rw [hc i j (by omega) (by omega)]
  exact ⟨fun h t ht ↦ by rw [show t=0 by omega]; exact h, fun h ↦ h 0 (by decide)⟩

theorem doubling (x : ℕ → G) (n w : ℕ) (c d : ℕ → ℕ)
    (base : Exact x n w c) (small : ∀ i, i+w ≤ n → c i < 4096)
    (compress : ∀ i j, i+(w+w) ≤ n → j+(w+w) ≤ n →
      (d i = d j ↔ pairRank c w i = pairRank c w j)) :
    Exact x n (w+w) d := by
  intro i j hi hj
  rw [compress i j hi hj, halves, ← base i j (by omega) (by omega),
      ← base (i+w) (j+w) (by omega) (by omega)]
  have si := small (i+w) (by omega)
  have sj := small (j+w) (by omega)
  unfold pairRank
  omega

theorem fits (a b : ℕ) (ha : a < 4096) (hb : b < 4096) :
    a * 4096 + b < 16777216 := by omega

def sites (c : ℕ → ℕ) (n w i : ℕ) : Finset ℕ :=
  (Finset.range n).filter fun j ↦ j+w ≤ n ∧ c j = c i

theorem contains (c : ℕ → ℕ) (n w i : ℕ) (pos : 0<w) (ok : i+w ≤ n) :
    i ∈ sites c n w i :=
  Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (by omega),ok,rfl⟩

theorem sameSites (x : ℕ → G) (n w i : ℕ) (ok : i+w ≤ n)
    (c d : ℕ → ℕ) (a : Exact x n w c) (b : Exact x n w d) :
    sites c n w i = sites d n w i := by
  ext j
  simp only [sites, Finset.mem_filter]
  by_cases valid : j+w ≤ n
  · rw [a j i valid ok,b j i valid ok]
  · simp [valid]

theorem bothFlags (s : Finset ℕ) (i : ℕ) (h : i ∈ s) :
    let hs : s.Nonempty := ⟨i,h⟩
    (s.min' hs < i ↔ ∃ k ∈ s, k < i) ∧ (i < s.max' hs ↔ ∃ k ∈ s, i < k) := by
  intro hs
  exact ⟨⟨fun a ↦ ⟨s.min' hs,Finset.min'_mem _ _,a⟩,
          fun ⟨k,hk,a⟩ ↦ lt_of_le_of_lt (Finset.min'_le _ _ hk) a⟩,
         ⟨fun a ↦ ⟨s.max' hs,Finset.max'_mem _ _,a⟩,
          fun ⟨k,hk,a⟩ ↦ lt_of_lt_of_le a (Finset.le_max' _ _ hk)⟩⟩

/- The right link carries the positional channel needed for comparing two
   distant cues. The hypotheses constrain the *last* occurrences precisely. -/
theorem latest (s : Finset ℕ) (i j : ℕ) (hi : i ∈ s) (hj : j ∈ s)
    (last : ∀ k ∈ s, k ≤ j) (after : i < j) :
    i < s.max' ⟨i,hi⟩ ∧ s.max' ⟨i,hi⟩ = j :=
  ⟨lt_of_lt_of_le after (Finset.le_max' _ _ hj),
    le_antisymm (last _ (Finset.max'_mem _ _)) (Finset.le_max' _ _ hj)⟩

theorem order_margin (a b u v ε d : ℝ) (pos : 0 < d) (margin : 2*ε*d < b-a)
    (left : u ≤ a/d + ε) (right : b/d - ε ≤ v) : u < v := by
  have h : 2*ε < (b-a)/d := (lt_div_iff pos).mpr margin
  rw [sub_div] at h
  linarith

/- Presence and a fixed local vector cannot express both signed orders.
   This restriction applies to this message, not the subsequent attention. -/
theorem presence_limit (m : H) (f : H → ℝ) (δ : ℝ) (pos : 0 < δ) :
    ¬ (δ ≤ f m ∧ f m ≤ -δ) := by
  rintro ⟨a,b⟩
  linarith

end EquiSymbol.PicturedRecurrence
