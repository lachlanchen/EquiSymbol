import Mathlib.Data.Finset.Lattice
import Mathlib.Order.Monotone.Basic
import Mathlib.Tactic.Tauto

/-!
Deciding the sequence of optical observations before source recovery.

A detector has stride four with a phase in [0,4). Source coordinates may
collapse on projection to the original resolution. We prove monotone repair
with integer clipping, legal gaps for cutting, and a radix lemma for the
host-side seam minimization. These results apply to address assignment before
white-flank trimming. Neither background nor cuts encode the answer.
-/

namespace EquiSymbol.PictureSeams

theorem phase (width column shift : ℕ) (h : shift < 4) :
    4 * column + shift < 4 * width ↔ column < width := by omega

theorem single_site (i j di dj : ℕ) (h : i < j) (hi : di < 4) :
    4 * i + di < 4 * j + dj := by omega

/-- Peak at column i, after subtracting its rank and accumulating. -/
def rise (raw : ℕ → ℕ) (i : ℕ) : ℕ :=
  (Finset.range (i+1)).sup fun j => raw j - j

def place (width count : ℕ) (raw : ℕ → ℕ) (i : ℕ) : ℕ :=
  i + min (rise raw i) (width - count)

theorem rise_mono (raw : ℕ → ℕ) {i j : ℕ} (h : i ≤ j) :
    rise raw i ≤ rise raw j := by
  exact Finset.sup_mono (Finset.range_mono (Nat.succ_le_succ h))

theorem strictly_sorted (width count : ℕ) (raw : ℕ → ℕ) :
    StrictMono (place width count raw) := by
  intro i j hij
  have h := rise_mono raw hij.le
  unfold place
  omega

theorem fits {width count : ℕ} (h : count ≤ width)
    (raw : ℕ → ℕ) {i : ℕ} (hi : i < count) : place width count raw i < width := by
  unfold place
  omega

theorem repair_fixed {width count : ℕ} {raw : ℕ → ℕ}
    (h : StrictMono raw) (endInside : raw count ≤ width) {i : ℕ} (hi : i < count) :
    place width count raw i = raw i := by
  have inc : ∀ a b : ℕ, a ≤ b → raw a + (b - a) ≤ raw b := by
    intro a b hb
    induction b, hb using Nat.le_induction with
    | base => simp
    | succ b _ ih =>
      have hx : raw b < raw (b+1) := h (Nat.lt_succ_self b)
      omega
  have lower : raw i - i ≤ rise raw i :=
    Finset.le_sup (f := fun j => raw j - j) (Finset.mem_range.mpr (Nat.lt_succ_self i))
  have upper : rise raw i ≤ raw i - i := by
    apply Finset.sup_le
    intro j hj
    have hji := Nat.le_of_lt_succ (Finset.mem_range.mp hj)
    have := inc j i hji
    omega
  have h₁ := inc 0 i (Nat.zero_le _)
  have h₂ := inc i count hi.le
  unfold place
  omega

theorem gap (w n : ℕ) (raw : ℕ → ℕ) (i : ℕ) :
    ∃ x, place w n raw i < x ∧ x ≤ place w n raw (i+1) :=
  ⟨_, strictly_sorted w n raw (Nat.lt_succ_self i), le_rfl⟩

/-- Any independently chosen seam in each adjacent gap leaves exactly
one peak in every interior half-open region, including at a tied cost. -/
theorem interior {p : ℕ → ℕ} (hp : StrictMono p) (s : ℕ → ℕ)
    (gap : ∀ i, p i < s i ∧ s i ≤ p (i+1)) (i j : ℕ) :
    s i ≤ p j ∧ p j < s (i+1) ↔ j = i+1 := by
  constructor
  · rintro ⟨h₁,h₂⟩
    have a := hp.lt_iff_lt.mp ((gap i).1.trans_le h₁)
    have b := hp.lt_iff_lt.mp (h₂.trans_le (gap (i+1)).2)
    omega
  · rintro rfl
    exact ⟨(gap i).2,(gap (i+1)).1⟩

/-- Concatenating a bounded minor key preserves the lexicographic order. -/
theorem radix {a b m i j : ℕ} (hi : i < m) (hj : j < m) :
    a * m + i < b * m + j ↔ a < b ∨ a = b ∧ i < j := by
  have carry {x y k : ℕ} (hk : k < m) (h : x < y) : x * m + k < y * m := by
    have p := Nat.mul_le_mul_right m (show x + 1 ≤ y from h)
    rw [Nat.add_mul, one_mul] at p
    omega
  rcases Nat.lt_trichotomy a b with h | h | h
  · have := carry hi h
    omega
  · subst b
    simp
  · have := carry hj h
    omega

/-- Minimize crossings, edge mismatch, maximum distance and column in turn. -/
theorem choose {a b d e r s i j width : ℕ}
    (hd : d < 4*width+128) (he : e < 4*width+128)
    (hr : r ≤ width) (hs : s ≤ width) (hi : i ≤ width) (hj : j ≤ width) :
    ((a*(4*width+128)+d)*(width+1)+r)*(width+1)+i <
    ((b*(4*width+128)+e)*(width+1)+s)*(width+1)+j ↔
    a < b ∨ a = b ∧ (d < e ∨ d = e ∧ (r < s ∨ r = s ∧ i < j)) := by
  have rd : r < width+1 := by omega
  have sd : s < width+1 := by omega
  have id' : i < width+1 := by omega
  have jd : j < width+1 := by omega
  have pack {x y u v m : ℕ} (hu : u < m) (hv : v < m) :
      x*m+u = y*m+v ↔ x=y ∧ u=v := by
    have f := @radix x y m u v hu hv
    have g := @radix y x m v u hv hu
    omega
  rw [radix id' jd, radix rd sd, pack rd sd, radix hd he, pack hd he]
  tauto

end EquiSymbol.PictureSeams
