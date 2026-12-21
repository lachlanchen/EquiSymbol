import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
A conditional reader supplies evidence for a change at one site.
The state can contain the whole visual field. A move fills one slot.
-/
noncomputable section
namespace EquiSymbol.IdiomPaths

variable {S M A H : Type} (put : S → M → S) (score : S → M → ℝ)

def arrive (x : S) : List M → S
  | [] => x
  | i :: is => arrive (put x i) is

def work (x : S) : List M → ℝ
  | [] => 0
  | i :: is => score x i + work (put x i) is

def curl (x : S) (i j : M) :=
  score x i + score (put x i) j - score x j - score (put x j) i

def flat := ∀ (x : S) (i j : M), curl put score x i j = 0

def permStable := ∀ (x : S) (l m : List M), l.Perm m →
  work put score x l = work put score x m

theorem swap_defect (x : S) (i j : M) (tail : List M)
    (square : put (put x i) j = put (put x j) i) :
    work put score x (i :: j :: tail) - work put score x (j :: i :: tail) =
      curl put score x i j := by
  simp only [work, curl, square]
  ring

theorem perm_of_flat (square : ∀ (x : S) (i j : M), put (put x i) j = put (put x j) i)
    (zero : flat put score) : permStable put score := by
  intro x l m order
  induction order generalizing x with
  | nil => rfl
  | cons i _h ih =>
    simp only [work, ih]
  | swap i j t =>
    exact sub_eq_zero.mp ((swap_defect put score x j i t (square x j i)).trans (zero x j i))
  | trans _h _g ih ig => exact (ih x).trans (ig x)

theorem flat_of_perm (agree : permStable put score) : flat put score := by
  intro x i j
  have h := agree x [i,j] [j,i] (List.Perm.swap j i [])
  simp only [work, add_zero] at h
  unfold curl
  linarith

theorem perm_iff (square : ∀ (x : S) (i j : M), put (put x i) j = put (put x j) i) :
    permStable put score ↔ flat put score :=
  ⟨flat_of_perm put score, perm_of_flat put score square⟩

theorem difference_log (w v z : ℝ) (hw : 0 < w) (hv : 0 < v) (hz : 0 < z) :
    Real.log (v / z) - Real.log (w / z) = Real.log v - Real.log w := by
  rw [Real.log_div hv.ne' hz.ne', Real.log_div hw.ne' hz.ne']
  ring

theorem telescopes (u : S → ℝ) (x : S) (moves : List M)
    (local_step : ∀ s i, score s i = u (put s i) - u s) :
    work put score x moves = u (arrive put x moves) - u x := by
  induction moves generalizing x with
  | nil => simp [work, arrive]
  | cons i is ih =>
    rw [work, local_step, ih, arrive]
    ring

theorem conditional_path (weight : S → ℝ) (partition : S → M → ℝ)
    (positive : ∀ s, 0 < weight s) (z : ∀ s i, 0 < partition s i)
    (x : S) (moves : List M)
    (law : ∀ s i, score s i =
        Real.log (weight (put s i) / partition s i) -
        Real.log (weight s / partition s i)) :
    work put score x moves = Real.log (weight (arrive put x moves) / weight x) := by
  rw [Real.log_div (positive _).ne' (positive _).ne']
  apply telescopes put score (fun s => Real.log (weight s))
  intro s i
  rw [law]
  exact difference_log _ _ _ (positive _) (positive _) (z _ _)

theorem cost_of_disagreement (x : S) (l m : List M) (u : S → ℝ) (e : ℝ)
    (same : arrive put x l = arrive put x m)
    (a : |work put score x l - (u (arrive put x l) - u x)| ≤ e)
    (b : |work put score x m - (u (arrive put x m) - u x)| ≤ e) :
    |work put score x l - work put score x m| / 2 ≤ e := by
  rw [same] at a
  rw [abs_le] at a b
  rw [div_le_iff₀ (by norm_num : (0:ℝ) < 2), abs_le]
  constructor <;> linarith

def mix (x y : ℕ → A) (i : ℕ) : ℕ → A := fun j => if j < i then x j else y j

def before (f : ℕ → A) (i : ℕ) := fun j : Fin i => f j.val
def afterAt (f : ℕ → A) (i : ℕ) := fun j : ℕ => f (i + 1 + j)

def inspect (f : ℕ → A) (i : ℕ) (left : (Fin i → A) → H)
    (right : (ℕ → A) → H) (combine : H → H → ℝ) :=
  combine (left (before f i)) (right (afterAt f i))

theorem splice (x y : ℕ → A) (i : ℕ) (left : (Fin i → A) → H)
    (right : (ℕ → A) → H) (combine : H → H → ℝ) :
    inspect (mix x y i) i left right combine =
      combine (left (before x i)) (right (afterAt y i)) := by
  have a : before (mix x y i) i = before x i := by
    funext j
    exact if_pos j.isLt
  have b : afterAt (mix x y i) i = afterAt y i := by
    funext j
    exact if_neg (by omega : ¬ i + 1 + j < i)
  unfold inspect
  rw [a,b]

theorem context_enrichment {a b c d : ℝ}
    (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) (hd : 0 < d) :
    Real.log (a / b) - Real.log (c / d) =
      Real.log (a / c) - Real.log (b / d) := by
  rw [Real.log_div ha.ne' hb.ne', Real.log_div hc.ne' hd.ne',
      Real.log_div ha.ne' hc.ne', Real.log_div hb.ne' hd.ne']
  ring

def bridge (l r p q : ℝ) := (l + r - (p + q)) / 2

theorem average_error (l r p q L P e : ℝ)
    (a : |l - L| ≤ e) (b : |r - L| ≤ e)
    (c : |p - P| ≤ e) (d : |q - P| ≤ e) :
    |bridge l r p q - (L - P)| ≤ 2*e := by
  rw [abs_le] at a b c d
  unfold bridge
  rw [abs_le]
  constructor <;> linarith

theorem robust_choice {I : Type} (w v : I → ℝ) (e : ℝ)
    (approximation : ∀ i, |w i - v i| ≤ 2*e) (i j : I)
    (observed : ∀ k, v k ≤ v j) (unique : ∀ k, k ≠ i → 4*e < w i - w k) :
    j = i := by
  by_contra h
  have x := (abs_le.mp (approximation i)).2
  have y := (abs_le.mp (approximation j)).1
  linarith [observed i, unique j h]

end EquiSymbol.IdiomPaths
