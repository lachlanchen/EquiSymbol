import Mathlib.Data.List.Basic
import Mathlib.Tactic.Ring

/-! Prefix fidelity for an incrementally updated history and the resulting closed
feedback loop. A row may comprise all layers' keys, values and position state. -/
namespace EquiSymbol.ContinuousInk

variable {R A I : Type}

/-- Slots past the used prefix are deliberately unconstrained. -/
def view (cells : Nat → R) (n : Nat) : List R :=
  (List.range n).map cells

def store (cells : Nat → R) (n : Nat) (x : R) : Nat → R :=
  fun j => if j = n then x else cells j

theorem same_view {cells other : Nat → R} (n : Nat)
    (h : ∀ j, j < n → cells j = other j) : view cells n = view other n := by
  unfold view
  exact List.map_congr_left (fun j hj => h j (List.mem_range.mp hj))

theorem store_view (cells : Nat → R) (n : Nat) (x : R) :
    view (store cells n x) (n+1) = view cells n ++ [x] := by
  have h : view (store cells n x) n = view cells n :=
    same_view n (fun j hj => if_neg (Nat.ne_of_lt hj))
  unfold view at h ⊢
  rw [List.range_succ, List.map_append, h]
  simp [store]

/- The step can process the complete previous history. It returns a new row
and a visible decision or stops. The next input is a reading of the decision. -/
variable (step : List R → I → Option (R × A)) (read : A → I)

def appendRun : Nat → List R → I → List R × List A
  | 0, cache, _ => (cache,[])
  | t+1, cache, entry =>
    match step cache entry with
    | none => (cache,[])
    | some (x,a) =>
      let rest := appendRun t (cache ++ [x]) (read a)
      (rest.1, a :: rest.2)

def slotRun : Nat → (Nat → R) → Nat → I → List R × List A
  | 0, cells, n, _ => (view cells n,[])
  | t+1, cells, n, entry =>
    match step (view cells n) entry with
    | none => (view cells n,[])
    | some (x,a) =>
      let rest := slotRun t (store cells n x) (n+1) (read a)
      (rest.1, a :: rest.2)

theorem preserves_closed_loop (t n : Nat) (cells : Nat → R) (start : I) :
    slotRun step read t cells n start = appendRun step read t (view cells n) start := by
  induction t generalizing cells n start with
  | zero => rfl
  | succ t ih =>
    simp only [slotRun, appendRun]
    cases step (view cells n) start with
    | none => rfl
    | some data =>
      rcases data with ⟨x,a⟩
      simp only [ih, store_view]

theorem no_stale_read (t n : Nat) (cells other : Nat → R) (start : I)
    (h : ∀ j, j < n → cells j = other j) :
    slotRun step read t cells n start = slotRun step read t other n start := by
  rw [preserves_closed_loop, preserves_closed_loop, same_view n h]

theorem dispatch_extent (n : Nat) (hn : 1 ≤ n) (hcap : n ≤ 4096) :
    let endPos := ((n-1)/128+1)*128
    n ≤ endPos ∧ endPos < n+128 ∧ endPos ≤ 4096 ∧
      (endPos+127)/128=(n+127)/128 := by
  dsimp
  omega

/-- Count only destinations of concatenation. A row is one position across
all layers. The answer has m recurrent calls after the initial decision. -/
def copied (n : Nat) : Nat → Nat
  | 0 => 0
  | m+1 => copied n m + (n + (m+1))

theorem copied_twice (n m : Nat) :
    2 * copied n m = m * (2*n + m + 1) := by
  induction m with
  | zero => simp [copied]
  | succ m ih =>
    rw [copied, Nat.mul_add, ih]
    ring

theorem full_no_history (n m : Nat) (h : 2 ≤ m) :
    n + m < copied n m := by
  obtain ⟨k,rfl⟩ := Nat.exists_eq_add_of_le h
  have p : 2 * copied n (2+k) = 2*(n+(2+k)) + 2*(n+1) + k*(2*n+k+3) := by
    rw [copied_twice]
    ring
  omega

theorem full_with_history (n m : Nat) (hn : 1 ≤ n) (h : 3 ≤ m) :
    2*(n + m) < copied n m := by
  obtain ⟨k,rfl⟩ := Nat.exists_eq_add_of_le h
  have p : 2 * copied n (3+k) = 4*(n+(3+k)) + 2*n + k*(2*n+k+3) := by
    rw [copied_twice]
    ring
  omega

end EquiSymbol.ContinuousInk
