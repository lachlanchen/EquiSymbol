import Init

/-!
A 96-column interval predictor in a sequence of up to 960 cells.
A question precedes a document. The score matrix reads a 96-row block against
192 keys, with right padding. The wire addresses the document alone. A second
map skips layout separators and retrieves the original rectangles. The statement
makes no assumption about the existence of a name for an input image.
-/

namespace EquiSymbol.OriginalSpan

def valid (prompt total start offset : Nat) : Prop :=
  prompt ≤ start ∧ start + offset < total ∧ offset < 96

def row (i : Nat) := i % 96
def origin (i : Nat) := (i / 96) * 96
def address (prompt i d : Nat) := (i - prompt) * 96 + d

/-- Both key addresses fit, including the last partial block. -/
theorem gather (i d : Nat) (hi : i < 960) (hd : d < 96) :
    origin i < 960 ∧ row i < 96 ∧ row i + d < 192 ∧
    origin i + row i = i ∧ origin i + (row i + d) = i + d := by
  unfold row origin
  omega

/-- Read out any contraction, with its specified rounding. Independent GEMM
implementations need not use the same arithmetic. -/
theorem contraction {S : Type} (dot : Nat → Nat → S) (query total i d : Nat)
    (ok : valid query total i d) (ht : total ≤ 960) :
    dot (origin i + row i) (origin i + (row i + d)) = dot i (i + d) := by
  obtain ⟨_, _, _, ha, hb⟩ := gather i d (by unfold valid at ok; omega) ok.2.2
  rw [ha,hb]

/-- The last endpoint is inclusive. The second factor carries length minus one. -/
theorem recover (q n i d : Nat) (ok : valid q n i d) (hn : n ≤ 960) :
    address q i d / 96 + q = i ∧ address q i d % 96 = d ∧
    i - q + (d + 1) ≤ n - q ∧ i - q < 1024 ∧ d < 128 := by
  unfold valid at ok
  unfold address
  omega

theorem injective (q n i d j e : Nat) (ha : valid q n i d)
    (hb : valid q n j e) (h : address q i d = address q j e) : i = j ∧ d = e := by
  unfold valid at ha hb
  unfold address at h
  omega

/-- All lengths allowed by the model and the visible document are reachable.
The larger address format on its own is not permission to read past the page. -/
theorem complete (q n p len : Nat) (a : 1 ≤ len) (b : len ≤ 96)
    (c : p + len ≤ n - q) :
    valid q n (q+p) (len-1) ∧ address q (q+p) (len-1) = p * 96 + (len-1) := by
  unfold valid address
  omega

def selected {G : Type} (pixels : Nat → G) (layout : Nat → Nat) (code k : Nat) :=
  pixels (layout (code / 96 + k))

theorem original {G : Type} (pixels : Nat → G) (layout : Nat → Nat)
    (q n i d k extent : Nat) (ok : valid q n i d) (hn : n ≤ 960) (hk : k ≤ d)
    (kept : ∀ r, r < n-q → layout r < extent) :
    let r := i-q+k
    r < n-q ∧ layout r < extent ∧
      selected pixels layout (address q i d) k = pixels (layout r) := by
  have h := (recover q n i d ok hn).1
  unfold valid at ok
  have he : address q i d / 96 = i-q := by omega
  exact ⟨by omega, kept _ (by omega), by simp only [selected, he]⟩

/-- Two indistinguishable representations can still return different marks.
Only equality of the address is needed. -/
theorem same_reading_distinct_ink {G R : Type} (first second : Nat → G)
    (layout : Nat → Nat) (estimate : (Nat → G) → R) (choose : R → Nat)
    (same : estimate first = estimate second) (k : Nat)
    (change : first (layout (choose (estimate first) / 96 + k)) ≠
      second (layout (choose (estimate first) / 96 + k))) :
    selected first layout (choose (estimate first)) k ≠
      selected second layout (choose (estimate second)) k := by
  rw [← same]
  exact change

/-- A chosen span stays strictly ahead if the change in its log score relative
to every competitor is smaller than its original lead. Scores may use a common
integer scale for all finite binary32 values. No exponentiation is needed. -/
theorem preserve (a b : Nat → Int) (win : Nat) (legal : Nat → Prop)
    (margin drift : Int) (lt : drift < margin)
    (lead : ∀ j, legal j → j ≠ win → margin ≤ a win - a j)
    (change : ∀ j, legal j → j ≠ win → b j - a j - (b win - a win) ≤ drift) :
    ∀ j, legal j → j ≠ win → b j < b win := by
  intro j hj ne
  have x := lead j hj ne
  have y := change j hj ne
  omega

/-- If the winning index changes, at least one competitor consumed the entire
pairwise lead. Equality allows a change of index through tie breaking. -/
theorem changed (a b : Nat → Int) (old new : Nat) (wins : b old ≤ b new) :
    a old - a new ≤ b new - a new - (b old - a old) := by
  omega

end EquiSymbol.OriginalSpan
