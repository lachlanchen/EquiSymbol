import Std

/-!
The maximization problems in the visual reader. Only equal positive keys create a
point. Treat each field as a maximum over legal witnesses with zero on emptiness.
In particular absence on one side of a gap cannot contribute a partial score.
-/
namespace EquiSymbol.InkAnchors

def Peak (p : Nat → Prop) (v : Nat) : Prop :=
  (∀ a, p a → a ≤ v) ∧ (v = 0 ∨ p v)

theorem peak_unique {p : Nat → Prop} {a b : Nat}
    (ha : Peak p a) (hb : Peak p b) : a = b := by
  apply Nat.le_antisymm
  · rcases ha.2 with h|h
    · omega
    exact hb.1 _ h
  · rcases hb.2 with h|h
    · omega
    exact ha.1 _ h

theorem union_peak {p q : Nat → Prop} {a b : Nat}
    (ha : Peak p a) (hb : Peak q b) : Peak (fun v => p v ∨ q v) (max a b) := by
  constructor
  · intro v h
    rcases h with h|h
    · have := ha.1 _ h
      omega
    have := hb.1 _ h
    omega
  · rcases Nat.le_total a b with h|h
    · rw [Nat.max_eq_right h]
      exact hb.2.imp_right Or.inr
    rw [Nat.max_eq_left h]
    exact ha.2.imp_right Or.inl

/-- A predecessor rectangle loses one skipped cell when extended by a single row or column. -/
def Decay (d : Nat) (p : Nat → Prop) (x : Nat) := ∃ y, p y ∧ x = y-d

theorem decay_peak (d : Nat) {p : Nat → Prop} {a : Nat}
    (h : Peak p a) : Peak (Decay d p) (a-d) := by
  constructor
  · rintro v ⟨t,ht,rfl⟩
    exact Nat.sub_le_sub_right (h.1 t ht) d
  rcases h.2 with hz|hp
  · left
    omega
  right
  exact ⟨a,hp,rfl⟩

/-- A strictly earlier row and column are required for a predecessor.
The score t of an exact endpoint is reduced by the distance to the inclusive corner.
Represent cells by 0-based coordinates, use exclusive matrix sizes. -/
def Box (p : Nat → Nat → Nat → Prop) (d m n a : Nat) :=
  ∃ i j t, i < m ∧ j < n ∧ p i j t ∧ a = t - d*((m-1-i)+(n-1-j))

theorem empty_box (p : Nat → Nat → Nat → Prop) (d m n : Nat)
    (h : m = 0 ∨ n = 0) : Peak (Box p d m n) 0 := by
  refine ⟨?_,Or.inl rfl⟩
  rintro _ ⟨_,_,_,_,_,_,_⟩
  omega

theorem split_box (p : Nat → Nat → Nat → Prop) (d m n a : Nat) :
    Box p d (m+1) (n+1) a ↔ p m n a ∨
      Decay d (fun t => Box p d m (n+1) t ∨ Box p d (m+1) n t) a := by
  constructor
  · rintro ⟨i,j,t,hi,hj,hp,rfl⟩
    by_cases r : i < m
    · right
      refine ⟨_, Or.inl ⟨i,j,t,r,hj,hp,rfl⟩,?_⟩
      rw [Nat.sub_sub t _ d, show m+1-1-i+(n+1-1-j)=(m-1-i+(n+1-1-j))+1 by omega,
        Nat.mul_succ]
    by_cases c : j < n
    · right
      refine ⟨_, Or.inr ⟨i,j,t,hi,c,hp,rfl⟩,?_⟩
      rw [Nat.sub_sub t _ d, show m+1-1-i+(n+1-1-j)=(m+1-1-i+(n-1-j))+1 by omega,
        Nat.mul_succ]
    left
    have : i=m := by omega
    have : j=n := by omega
    subst i
    subst j
    simpa using hp
  · rintro (h|⟨w,(⟨i,j,t,r,c,hp,rfl⟩|⟨i,j,t,r,c,hp,rfl⟩),rfl⟩)
    · exact ⟨m,n,a,by omega,by omega,h,by simp⟩
    · refine ⟨i,j,t,by omega,c,hp,?_⟩
      rw [Nat.sub_sub t _ d, show m+1-1-i+(n+1-1-j)=(m-1-i+(n+1-1-j))+1 by omega,
        Nat.mul_succ]
    refine ⟨i,j,t,r,by omega,hp,?_⟩
    rw [Nat.sub_sub t _ d, show m+1-1-i+(n+1-1-j)=(m+1-1-i+(n-1-j))+1 by omega,
      Nat.mul_succ]

/-- One rolling update in chains. The corner score is the new endpoint.
The other two maxima can be read before overwriting the previous row. -/
theorem rolling {p : Nat → Nat → Nat → Prop} {d m n c u v : Nat}
    (corner : Peak (p m n) c) (up : Peak (Box p d m (n+1)) u)
    (left : Peak (Box p d (m+1) n) v) :
    Peak (Box p d (m+1) (n+1)) (max c (max u v - d)) := by
  have h := union_peak corner (decay_peak d (union_peak up left))
  refine ⟨fun t ht => h.1 _ ((split_box p d m n t).mp ht),?_⟩
  exact h.2.imp_right (split_box p d m n _).mpr

/-- Nonempty chains. If decay exhausts a path, restart at the current match. -/
inductive Chain (hit : Nat → Nat → Prop) (d : Nat) : Nat → Nat → Nat → Prop where
| first (i j : Nat) (h : hit i j) : Chain hit d i j 4
| step {i j t m n : Nat} (prev : Chain hit d i j t)
    (row : i < m) (col : j < n) (h : hit m n) :
    Chain hit d m n (t - d*((m-1-i)+(n-1-j)) + 4)

variable {hit : Nat → Nat → Prop} {d m n t : Nat}

/-- At a match use only the diagonal predecessor maximum.
At any other point, in particular at an erased key, the endpoint is absent. -/
theorem endpoint {a : Nat} (h : Peak (Box (Chain hit d) d m n) a)
    [Decidable (hit m n)] :
    Peak (Chain hit d m n) (if hit m n then a+4 else 0) := by
  by_cases e : hit m n
  · rw [if_pos e]
    constructor
    · intro u hu
      cases hu with
      | first => omega
      | @step i j v _ _ prev row col vh =>
        have := h.1 _ ⟨i,j,v,row,col,prev,rfl⟩
        omega
    right
    rcases h.2 with h0|⟨i,j,v,row,col,prev,rfl⟩
    · rw [h0]
      exact Chain.first m n e
    exact Chain.step prev row col e
  rw [if_neg e]
  refine ⟨?_,Or.inl rfl⟩
  intro u hu
  cases hu <;> contradiction

theorem chain_bound (c : Chain hit d m n t) : t ≤ 4*(m+1) ∧ t ≤ 4*(n+1) := by
  induction c <;> omega

/-- A full-score ending chain must contain the entire question prefix as a
contiguous diagonal at this position when the gap penalty is positive. -/
def Diagonal (hit : Nat → Nat → Prop) (m n : Nat) :=
  ∀ u, u ≤ m → u ≤ n ∧ hit (m-u) (n-u)

theorem full (c : Chain hit d m n t) (positive : d>0) (eq : t = 4*(m+1)) :
    Diagonal hit m n := by
  induction c with
  | first i j h =>
    intro u hu
    have : u=0 := by omega
    subst u
    exact ⟨Nat.zero_le _,h⟩
  | @step i j a v w prev row col h ih =>
    have bound := chain_bound prev
    have zero : v-1-i+(w-1-j)=0 := by
      by_cases z : v-1-i+(w-1-j) = 0
      · exact z
      have nz := Nat.mul_pos positive (Nat.pos_of_ne_zero z)
      omega
    have suffix := ih (by omega)
    intro u hu
    cases u with
    | zero => exact ⟨Nat.zero_le _,h⟩
    | succ u =>
      have hp := suffix u (by omega)
      have e : v-(u+1) = i-u := by omega
      have f : w-(u+1) = j-u := by omega
      rw [e,f]
      exact ⟨by omega,hp.2⟩

theorem attain (diag : Diagonal hit m n) (cost : Nat) :
    Chain hit cost m n (4*(m+1)) := by
  induction m generalizing n with
  | zero => exact Chain.first 0 n (diag 0 (Nat.le_refl _)).2
  | succ m ih =>
    have size := (diag (m+1) (Nat.le_refl _)).1
    cases n with
    | zero => omega
    | succ n =>
      have h : Diagonal hit m n := by
        intro u hu
        have q := diag (u+1) (by omega)
        simp only [Nat.add_sub_add_right] at q
        exact ⟨by omega,q.2⟩
      have c := Chain.step (ih h) (Nat.lt_succ_self _) (Nat.lt_succ_self _)
        (diag 0 (by omega)).2
      rw [show 4*(m+1+1) = 4*(m+1) + 4 by omega]
      simpa using c

/-- Any ordered bridge is bounded by one complete reading of the question.
The unrestricted sum can spend the same question site twice. -/
theorem bridge_bound {len i k j r a b : Nat} {right : Nat → Nat → Prop}
    (left : Chain hit d i j a) (next : Chain right d (len-1-k) r b)
    (ordered : i<k) (stop : k<len) : a+b ≤ 4*len := by
  have := chain_bound left
  have := chain_bound next
  omega

theorem bridge_full {len i k j r a b : Nat} {right : Nat → Nat → Prop}
    (left : Chain hit d i j a) (next : Chain right d (len-1-k) r b)
    (ordered : i<k) (stop : k<len) (positive : 0<d) (eq : a+b = 4*len) :
    i+1=k ∧ Diagonal hit i j ∧ Diagonal right (len-1-k) r := by
  have := chain_bound left
  have := chain_bound next
  exact ⟨by omega, full left positive (by omega), full next positive (by omega)⟩

/-- Condition on one right-question index and a fixed answer boundary.
The left choices range over strictly earlier indices and the right choices
range over all admissible widths. Both witnesses must exist. -/
def PairAt (p q : Nat → Prop) (v : Nat) :=
  ∃ a b, p a ∧ q b ∧ a>0 ∧ b>0 ∧ v = a+b

def combine (x y : Nat) := if x=0 ∨ y=0 then 0 else x+y

theorem pair_peak {p q : Nat → Prop} {a b : Nat}
    (hp : Peak p a) (hq : Peak q b) : Peak (PairAt p q) (combine a b) := by
  unfold combine
  constructor
  · rintro _ ⟨x,y,px,qy,_,_,rfl⟩
    have := hp.1 x px
    have := hq.1 y qy
    split <;> omega
  split
  · exact Or.inl rfl
  rcases hp.2 with h|h
  · omega
  rcases hq.2 with g|g
  · omega
  exact Or.inr ⟨a,b,h,g,by omega,by omega,rfl⟩

/-- The right window moves to the left. A nearer point of equal or
greater score dominates the older one in every remaining legal window. -/
theorem drop_older (s t u new old width : Nat)
    (future : s<t) (nearer : t<u) (live : u≤s+width) (win : old≤new) :
    s<t ∧ t≤s+width ∧ max old new = new := by omega

/-- If a legal maximum already equals the row maximum under the looser rule,
no admissible relaxation can improve it. -/
theorem relaxation {p q : Nat → Prop} {x y : Nat}
    (hp : Peak p x) (hq : Peak q y) (sub : ∀ a, p a → q a) :
    x ≤ y ∧ (x=y ↔ y=0 ∨ p y) := by
  have le : x ≤ y := by
    rcases hp.2 with h|h
    · omega
    exact hq.1 _ (sub x h)
  refine ⟨le,?_,?_⟩
  · intro e
    rw [←e]
    exact hp.2
  rintro (e|e)
  · omega
  exact Nat.le_antisymm le (hp.1 y e)

/-- The exact saturation criterion concerns raw integers. Two different
scores can be identified by the reader's byte companding. -/
def byte (x : Nat) := (510*x+(32+x))/(2*(32+x))
theorem quantization : byte 112 = 198 ∧ byte 110 = 198 := by decide

end EquiSymbol.InkAnchors
