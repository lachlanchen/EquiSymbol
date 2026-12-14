import Mathlib.Data.Real.Basic

/-!
An image of width W is cut at integer coordinates j between columns j-1 and j.
Cuts are stored last first. A legal path appends j only to a path whose last
coordinate was at most j-d. Using an arbitrary monotone accumulator avoids
assuming that adding the same floating point cost is strictly order preserving.
The executable reader stores the predecessor indices in place of whole lists.
-/
noncomputable section
namespace EquiSymbol.InkRun

structure Path where
  value : ℝ
  cuts : List ℕ

def empty : Path := ⟨0,[]⟩
def extend (a : ℝ → ℝ → ℝ) (f : ℕ → ℕ → ℝ) (n j : ℕ) (p : Path) : Path :=
  ⟨a p.value (f n j),j :: p.cuts⟩

/-- On equal scores keep the earlier prefix. -/
def keep : Option Path → Option Path → Option Path
  | none,y => y
  | x,none => x
  | some p,some q => if p.value < q.value then some q else some p

def Best (P : Path → Prop) : Option Path → Prop
  | none => ∀ p, ¬ P p
  | some p => P p ∧ ∀ q, P q → q.value ≤ p.value

theorem ties (p q : Path) (h : p.value = q.value) :
    keep (some p) (some q) = some p := by
  simp [keep,h]

theorem keep_best {P Q : Path → Prop} {x y : Option Path}
    (hx : Best P x) (hy : Best Q y) : Best (fun p => P p ∨ Q p) (keep x y) := by
  cases x with
  | none =>
    cases y with
    | none => exact fun p => fun h => h.elim (hx p) (hy p)
    | some q =>
      exact ⟨Or.inr hy.1,fun t h => h.elim (fun u => (hx t u).elim) (hy.2 t)⟩
  | some p =>
    cases y with
    | none =>
      exact ⟨Or.inl hx.1,fun t h => h.elim (hx.2 t) (fun u => (hy t u).elim)⟩
    | some q =>
      simp only [keep]
      split
      · next h =>
        exact ⟨Or.inr hy.1,fun t u => u.elim (fun v => (hx.2 t v).trans h.le) (hy.2 t)⟩
      · next h =>
        exact ⟨Or.inl hx.1,fun t u =>
          u.elim (hx.2 t) (fun v => (hy.2 t v).trans (le_of_not_gt h))⟩

def scanTo (row : ℕ → Option Path) : ℕ → Option Path
  | 0 => none
  | w+1 => keep (scanTo row w) (row (w+1))

theorem scanTo_best (row : ℕ → Option Path) (P : ℕ → Path → Prop)
    (h : ∀ j, Best (P j) (row j)) (w : ℕ) :
    Best (fun p => ∃ j, 0 < j ∧ j ≤ w ∧ P j p) (scanTo row w) := by
  induction w with
  | zero =>
    intro p hp
    obtain ⟨i,hi,hi',_⟩ := hp
    omega
  | succ w ih =>
    have e : (fun p => ∃ j, 0 < j ∧ j ≤ w+1 ∧ P j p) =
        (fun p => (∃ j, 0 < j ∧ j ≤ w ∧ P j p) ∨ P (w+1) p) := by
      funext p
      apply propext
      constructor
      · rintro ⟨j,hj,hw,hp⟩
        by_cases he : j = w+1
        · exact Or.inr (he ▸ hp)
        · exact Or.inl ⟨j,hj,by omega,hp⟩
      · rintro (⟨j,hj,hw,hp⟩|hp)
        · exact ⟨j,hj,by omega,hp⟩
        · exact ⟨w+1,by omega,le_rfl,hp⟩
    rw [e,scanTo]
    exact keep_best ih (h _)

variable (a : ℝ → ℝ → ℝ) (f : ℕ → ℕ → ℝ) (d : ℕ)

def legal : ℕ → ℕ → Path → Prop
  | 0,_w,p => p = empty
  | n+1,w,p => ∃ j, 0 < j ∧ j ≤ w ∧ d ≤ j ∧
      ∃ prev, legal n (j-d) prev ∧ p = extend a f n j prev

def best : ℕ → ℕ → Option Path
  | 0,_w => some empty
  | n+1,w => scanTo (fun j =>
    if d ≤ j then (best n (j-d)).map (extend a f n j) else none) w

theorem global (mon : ∀ x y z, x ≤ y → a x z ≤ a y z) (n w : ℕ) :
    Best (legal a f d n w) (best a f d n w) := by
  induction n generalizing w with
  | zero =>
    simp only [best,Best,legal]
    exact ⟨trivial,fun t ht => ht ▸ le_rfl⟩
  | succ n ih =>
    rw [best]
    simp only [legal]
    apply scanTo_best _ (fun j p => d ≤ j ∧ ∃ t, legal a f d n (j-d) t ∧ p = extend a f n j t)
    intro j
    by_cases h : d ≤ j
    · simp only [if_pos h]
      have prior := ih (j-d)
      cases hj : best a f d n (j-d) with
      | none =>
        rw [hj] at prior
        intro p hp
        obtain ⟨_,t,ht,_⟩ := hp
        exact prior t ht
      | some t =>
        rw [hj] at prior
        refine ⟨⟨h,t,prior.1,rfl⟩,?_⟩
        rintro _ ⟨_,v,hv,rfl⟩
        exact mon _ _ _ (prior.2 _ hv)
    · simp only [if_neg h]
      exact fun _ hx => h hx.1

theorem lengths (n w : ℕ) (p : Path) (hp : legal a f d n w p) :
    p.cuts.length = n ∧ n*d ≤ w := by
  induction n generalizing w p with
  | zero =>
    simp only [legal] at hp
    subst p
    simp [empty]
  | succ n ih =>
    obtain ⟨j,_,hj,hd,t,ht,rfl⟩ := hp
    obtain ⟨hlen,hw⟩ := ih _ _ ht
    exact ⟨by simp [extend,hlen],by rw [Nat.succ_mul]; omega⟩

theorem feasible (hd : 0 < d) (n w : ℕ) (hw : n*d ≤ w) :
    ∃ p, legal a f d n w p := by
  induction n generalizing w with
  | zero => exact ⟨empty,rfl⟩
  | succ n ih =>
    rw [Nat.succ_mul] at hw
    obtain ⟨t,ht⟩ := ih (w-d) (by omega)
    exact ⟨extend a f n w t,w,by omega,le_rfl,by omega,t,ht,rfl⟩

theorem cut_image (mon : ∀ x y z, x ≤ y → a x z ≤ a y z) (hd : 0 < d)
    (n W : ℕ) (size : (n+1)*d ≤ W) :
    ∃ p, best a f d n (W-d) = some p ∧ p.cuts.length = n ∧
      legal a f d n (W-d) p ∧ ∀ q, legal a f d n (W-d) q → q.value ≤ p.value := by
  have h := global a f d mon n (W-d)
  cases e : best a f d n (W-d) with
  | none =>
    rw [e] at h
    rw [Nat.succ_mul] at size
    obtain ⟨p,hp⟩ := feasible a f d hd n (W-d) (by omega)
    exact (h p hp).elim
  | some p =>
    rw [e] at h
    exact ⟨p,rfl,(lengths a f d _ _ _ h.1).1,h⟩

/-- Each rectangle owns its leading edge. The final extent is exclusive. -/
def wide (gap : ℕ) : ℕ → List ℕ → Prop
  | w, [] => gap ≤ w
  | w, j::js => j+gap ≤ w ∧ wide gap j js

def copies (x : ℕ) : ℕ → List ℕ → ℕ
  | w, [] => if x < w then 1 else 0
  | w, j::js => (if j ≤ x ∧ x < w then 1 else 0) + copies x j js

theorem rectangles {p : Path} {n w W : ℕ} (ok : legal a f d n w p)
    (hm : w+d ≤ W) : wide d W p.cuts := by
  induction n generalizing w W p with
  | zero =>
    simp only [legal] at ok
    subst p
    simp only [empty,wide]
    omega
  | succ n ih =>
    obtain ⟨j,_,hj,hd,t,ht,rfl⟩ := ok
    exact ⟨by omega,ih ht (by omega)⟩

theorem one_copy (W x : ℕ) (xs : List ℕ) (ok : wide d W xs) :
    copies x W xs = if x < W then 1 else 0 := by
  induction xs generalizing W with
  | nil => rfl
  | cons j js ih =>
    rw [copies,ih j ok.2]
    have hj := ok.1
    split_ifs <;> omega

theorem pixel_integrity {p : Path} {n W : ℕ} (hd : d ≤ W)
    (ok : legal a f d n (W-d) p) (x : ℕ) (hx : x < W) :
    copies x W p.cuts = 1 := by
  rw [one_copy d W x p.cuts (rectangles a f d ok (by omega)), if_pos hx]

end EquiSymbol.InkRun
