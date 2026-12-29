import Mathlib.Data.Nat.Find

/-!
A margin-free visual state is exactly the quotient by translation of nonwhite
marks after thresholding. The first claim works for arbitrary, even disconnected
support. The second concerns the original pixels at projected addresses.
-/

namespace EquiSymbol.PaperMargin

/-- A grey page continued by white outside the photograph. -/
def quiet (level : ℕ) := if level < 224 then level else 255

abbrev Photo := ℤ → ℤ → ℕ

structure Page where
  raw : Photo
  left : ℤ
  top : ℤ
  right : ℤ
  bottom : ℤ
  bounds : ∀ x y, quiet (raw x y) ≠ 255 →
    left ≤ x ∧ x < right ∧ top ≤ y ∧ y < bottom
  west : ∃ y, quiet (raw left y) ≠ 255
  east : ∃ y, quiet (raw (right-1) y) ≠ 255
  north : ∃ x, quiet (raw x top) ≠ 255
  south : ∃ x, quiet (raw x (bottom-1)) ≠ 255

/-- Relative visual input including the eight-pixel halo. Outside the
bounded frame this is uniquely extended by white. -/
def screen (p : Page) : Photo :=
  fun x y => quiet (p.raw (x+p.left-8) (y+p.top-8))

def Shift (p q : Page) (dx dy : ℤ) :=
  ∀ x y, quiet (p.raw x y) = quiet (q.raw (x+dx) (y+dy))

theorem dim_ink (u : ℕ) : quiet u ≠ 255 ↔ u < 224 := by
  unfold quiet
  split <;> omega

theorem outside (p : Page) (x y : ℤ)
    (h : x < 8 ∨ p.right-p.left+8 ≤ x ∨ y < 8 ∨ p.bottom-p.top+8 ≤ y) :
    screen p x y = 255 := by
  by_contra h'
  have := p.bounds _ _ h'
  omega

theorem reverse {p q : Page} {dx dy : ℤ} (h : Shift p q dx dy) :
    Shift q p (-dx) (-dy) := by
  intro x y
  rw [h]
  have hx : x + -dx + dx = x := by omega
  have hy : y + -dy + dy = y := by omega
  rw [hx,hy]

theorem includes {p q : Page} {dx dy : ℤ} (h : Shift p q dx dy) :
    q.left ≤ p.left+dx ∧ p.right+dx ≤ q.right ∧
    q.top ≤ p.top+dy ∧ p.bottom+dy ≤ q.bottom := by
  have inside : ∀ x y, quiet (p.raw x y) ≠ 255 →
      q.left ≤ x+dx ∧ x+dx < q.right ∧
      q.top ≤ y+dy ∧ y+dy < q.bottom := by
    intro x y hx
    rw [h] at hx
    exact q.bounds _ _ hx
  obtain ⟨u,hu⟩ := p.west
  obtain ⟨v,hv⟩ := p.east
  obtain ⟨r,hr⟩ := p.north
  obtain ⟨s,hs⟩ := p.south
  have := inside _ _ hu
  have := inside _ _ hv
  have := inside _ _ hr
  have := inside _ _ hs
  omega

theorem coordinates {p q : Page} {dx dy : ℤ} (h : Shift p q dx dy) :
    q.left = p.left+dx ∧ q.right = p.right+dx ∧
    q.top = p.top+dy ∧ q.bottom = p.bottom+dy := by
  have a := includes h
  have b := includes (reverse h)
  omega

theorem identical {p q : Page} {dx dy : ℤ} (h : Shift p q dx dy) :
    screen p = screen q := by
  obtain ⟨l,_,t,_⟩ := coordinates h
  funext x y
  unfold screen
  rw [h]
  rw [show x+p.left-8+dx=x+q.left-8 by omega,
      show y+p.top-8+dy=y+q.top-8 by omega]

theorem complete (p q : Page) :
    screen p = screen q ↔ ∃ x y, Shift p q x y := by
  constructor
  · intro h
    refine ⟨q.left-p.left,q.top-p.top,?_⟩
    intro x y
    have v := congrFun (congrFun h (x-p.left+8)) (y-p.top+8)
    unfold screen at v
    rw [show x-p.left+8+p.left-8=x by omega, show y-p.top+8+p.top-8=y by omega,
      show x-p.left+8+q.left-8=x+(q.left-p.left) by omega,
      show y-p.top+8+q.top-8=y+(q.top-p.top) by omega] at v
    exact v
  · rintro ⟨_,_,h⟩
    exact identical h

/-- Exact condition for any prediction on the original page to be representable
on the canonical visual input, with no restriction on its output type.
A nonempty output alphabet supplies arbitrary values off the range. -/
theorem learnable {α : Type} [Nonempty α] (f : Page → α) :
    (∃ g : Photo → α, ∀ p, g (screen p) = f p) ↔
      ∀ (p q : Page) (dx dy : ℤ), Shift p q dx dy → f p = f q := by
  letI := Classical.propDecidable
  constructor
  · rintro ⟨g,h⟩ p q dx dy he
    rw [← h p, ← h q, identical he]
  · intro h
    let existsPage := fun x : Photo => ∃ p, screen p = x
    let back : Photo → α := fun x =>
      if a : existsPage x then f (Classical.choose a) else Classical.choice inferInstance
    refine ⟨back,?_⟩
    intro p
    have a : existsPage (screen p) := ⟨p,rfl⟩
    have h' : screen (Classical.choose a) = screen p := Classical.choose_spec a
    obtain ⟨dx,dy,k⟩ := (complete _ _).mp h'
    dsimp only [back]
    rw [dif_pos a]
    exact h _ _ dx dy k

/-- A half-open interval. -/
structure Box where
  lo : ℤ
  hi : ℤ

def clip (l r : ℤ) (b : Box) :=
  Box.mk (max l (b.lo+l-8)) (min r (b.hi+l-8))

def move (d : ℤ) (b : Box) := Box.mk (b.lo+d) (b.hi+d)

theorem clipping (l r d : ℤ) (b : Box) :
    clip (l+d) (r+d) b = move d (clip l r b) := by
  unfold clip move
  dsimp
  congr 1 <;> omega

theorem admissible (d : ℤ) (b : Box) :
    (move d b).lo < (move d b).hi ↔ b.lo < b.hi := by
  unfold move
  dsimp
  omega

def mapped (p : Page) (a : Box × Box) :=
  (clip p.left p.right a.1, clip p.top p.bottom a.2)

def offset (dx dy : ℤ) (a : Box × Box) := (move dx a.1,move dy a.2)

/-- Translate a whole output tape in one pass, even if the number of
locations, their length and their order depend on all the input pixels. -/
theorem addresses (read : Photo → List (Box × Box)) {p q : Page} {dx dy : ℤ}
    (h : Shift p q dx dy) :
    (read (screen q)).map (mapped q) =
      ((read (screen p)).map (mapped p)).map (offset dx dy) := by
  obtain ⟨l,r,t,b⟩ := coordinates h
  have hmap : mapped q = (offset dx dy) ∘ mapped p := by
    funext a
    unfold mapped offset
    simp only [Function.comp_apply,l,r,t,b,clipping]
  rw [List.map_map, hmap, identical h]

def tighten (b : Box) (a z : ℤ) := Box.mk (max b.lo (a-1)) (min b.hi (z+2))

theorem commutes (b : Box) (a z d : ℤ) :
    tighten (move d b) (a+d) (z+d) = move d (tighten b a z) := by
  unfold tighten move
  dsimp
  congr 1 <;> omega

theorem keeps_dark (b : Box) (a z x : ℤ) (ha : a ≤ x) (hz : x ≤ z)
    (hl : b.lo ≤ x) (hr : x < b.hi) :
    (tighten b a z).lo ≤ x ∧ x < (tighten b a z).hi := by
  unfold tighten
  dsimp
  omega

theorem same_foreground {ι : Type} (B : ι → Box) (a z : ι → ℤ)
    (ink : ℤ → Prop)
    (bounds : ∀ i x, ink x → (B i).lo ≤ x → x < (B i).hi → a i ≤ x ∧ x ≤ z i)
    (x : ℤ) :
    (ink x ∧ ∃ i, (tighten (B i) (a i) (z i)).lo ≤ x ∧ x < (tighten (B i) (a i) (z i)).hi) ↔
      (ink x ∧ ∃ i, (B i).lo ≤ x ∧ x < (B i).hi) := by
  constructor
  · rintro ⟨hx,i,hl,hr⟩
    refine ⟨hx,i,?_⟩
    unfold tighten at hl hr
    dsimp at hl hr
    omega
  · rintro ⟨hx,i,hl,hr⟩
    obtain ⟨w,h⟩ := bounds i x hx hl hr
    exact ⟨hx,i,keeps_dark _ _ _ _ w h hl hr⟩

end EquiSymbol.PaperMargin
