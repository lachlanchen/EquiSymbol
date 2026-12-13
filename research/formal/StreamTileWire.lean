import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
The integer Walsh circuit. The leading bit chooses the two consecutive
halves paired by the last stage. All divisions round exactly on the
image. We retain the sign-opposed half implicitly. The wire format and
projection into a particular optical model are tested separately.
-/

namespace EquiSymbol.TileWire

def Index : Nat → Type
  | 0 => Unit
  | n+1 => Bool × Index n

abbrev Block (n : Nat) := Index n → ℤ

def fw : (n : Nat) → Block n → Block n
  | 0, x => x
  | n+1, x => fun i =>
    let a := fw n (fun j => x (false,j)) i.2
    let b := fw n (fun j => x (true,j)) i.2
    if i.1 then a-b else a+b

def inv : (n : Nat) → Block n → Block n
  | 0, x => x
  | n+1, x => fun i =>
    inv n (fun j => if i.1 then (x (false,j) - x (true,j))/2
                            else (x (false,j) + x (true,j))/2) i.2

theorem restore (n : Nat) (x : Block n) : inv n (fw n x) = x := by
  induction n with
  | zero => rfl
  | succ n ih =>
    funext i
    obtain ⟨b,i⟩ := i
    cases b
    · have two (a b : ℤ) : (a+b+(a-b))/2=a := by omega
      simp only [inv,fw,Bool.false_eq_true,↓reduceIte,two,ih]
    · have two (a b : ℤ) : (a+b-(a-b))/2=b := by omega
      simp only [inv,fw,Bool.false_eq_true,↓reduceIte,two,ih]

theorem add (n : Nat) (x y : Block n) :
    fw n (fun i => x i + y i) = (fun j => fw n x j + fw n y j) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    funext i
    obtain ⟨b,i⟩ := i
    cases b <;> simp only [fw,Bool.false_eq_true,↓reduceIte,ih] <;> ring

def change (n : Nat) (x e : Block n) :=
  fun j => fw n x j + fw n e j

theorem intervention (n : Nat) (x e : Block n) :
    inv n (change n x e) = (fun i => x i + e i) := by
  unfold change
  rw [← add, restore]

theorem untouched (n : Nat) (x e : Block n) (i : Index n) (he : e i = 0) :
    inv n (change n x e) i = x i := by
  rw [intervention]
  simp [he]

theorem reverse_edit (n : Nat) (x e : Block n) :
    (fun j => change n x e j - fw n e j) = fw n x := by
  funext
  simp [change]

def band (n : Nat) (B : ℤ) (x : Block n) := ∀ i, -B ≤ x i ∧ x i ≤ B

theorem forward_bound (n : Nat) (B : ℤ) (x : Block n) (hx : band n B x) :
    band n (2^n*B) (fw n x) := by
  induction n with
  | zero => simpa [fw] using hx
  | succ n ih =>
    intro i
    obtain ⟨b,i⟩ := i
    have h1 := ih (fun j => x (false,j)) (fun j => hx (false,j)) i
    have h2 := ih (fun j => x (true,j)) (fun j => hx (true,j)) i
    cases b <;> simp only [fw,Bool.false_eq_true,↓reduceIte,pow_succ] <;> constructor <;>
      linarith [h1.1,h1.2,h2.1,h2.2]

theorem half_bound (B a b : ℤ) (ha : -B ≤ a ∧ a ≤ B) (hb : -B ≤ b ∧ b ≤ B) :
    (-B ≤ (a+b)/2 ∧ (a+b)/2 ≤ B) ∧ (-B ≤ (a-b)/2 ∧ (a-b)/2 ≤ B) := by
  omega

theorem inverse_bound (n : Nat) (B : ℤ) (x : Block n) (hx : band n B x) :
    band n B (inv n x) := by
  induction n with
  | zero => exact hx
  | succ n ih =>
    intro i
    obtain ⟨b,i⟩ := i
    cases b
    · simp only [inv,Bool.false_eq_true,↓reduceIte]
      exact ih _ (fun j => (half_bound B _ _ (hx (false,j)) (hx (true,j))).1) i
    · simp only [inv,↓reduceIte]
      exact ih _ (fun j => (half_bound B _ _ (hx (false,j)) (hx (true,j))).2) i

theorem fit_int64 (a b : ℤ)
    (ha : -(2^59) ≤ a ∧ a ≤ 2^59) (hb : -(2^59) ≤ b ∧ b ≤ 2^59) :
    (-(2^63) ≤ a+b ∧ a+b < 2^63) ∧ (-(2^63) ≤ a-b ∧ a-b < 2^63) := by
  omega

theorem production (x : Block 16) (hx : band 16 (128*2^36) x) :
    band 16 (2^59) (fw 16 x) := by
  have h : (2:ℤ)^59 = 2^16*(128*2^36) := by decide
  rw [h]
  exact forward_bound 16 _ _ hx

/-- For each set address bit negate the half with the corresponding
    output bit set. This is the sign mask used by the direct edit. -/
def direction : (n : Nat) → Index n → ℤ → Block n
  | 0, _, d => fun _ => d
  | n+1, c, d => fun i =>
    let z := direction n c.2 d i.2
    if c.1 && i.1 then -z else z

def spike : (n : Nat) → Index n → ℤ → Block n
  | 0, _, d => fun _ => d
  | n+1, c, d => fun i =>
    if c.1 = i.1 then spike n c.2 d i.2 else 0

theorem zero (n : Nat) : fw n (fun _ => 0) = (fun _ => 0) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    funext i
    simp [fw,ih]

theorem sign_mask (n : Nat) (c : Index n) (d : ℤ) :
    fw n (spike n c d) = direction n c d := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨u,c⟩ := c
    funext j
    obtain ⟨v,i⟩ := j
    cases u <;> cases v <;> simp [fw,spike,direction,ih,zero]

open scoped Classical in
theorem coordinate (n : Nat) (c : Index n) (d : ℤ) (i : Index n) :
    spike n c d i = if c=i then d else 0 := by
  classical
  induction n with
  | zero =>
    obtain ⟨⟩ := c
    obtain ⟨⟩ := i
    simp [spike]
  | succ n ih =>
    obtain ⟨u,c⟩ := c
    obtain ⟨v,i⟩ := i
    have p : ((u,c) : Index (n+1)) = (v,i) ↔ (u=v ∧ c=i) := by
      exact Prod.mk.injEq u c v i |>.to_iff
    simp only [spike,ih,p]
    split <;> simp_all

open scoped Classical in
theorem projected_intervention (n : Nat) (c : Index n) (x : Block n) (d : ℤ) (i : Index n) :
    inv n (fun j => fw n x j + direction n c d j) i = x i + (if c=i then d else 0) := by
  rw [← sign_mask]
  exact (congrFun (intervention n x (spike n c d)) i).trans (congrArg (x i + ·) (coordinate n c d i))

theorem parity (a b : ℤ) :
    (a+b+(a-b))%2=0 ∧ (a+b-(a-b))%2=0 := by
  omega

end EquiSymbol.TileWire
