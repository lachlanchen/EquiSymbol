import Mathlib.Data.Nat.Find
import Mathlib.Data.List.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
The source is a sequence of physical cells. Each cell has a set of
possible observed spellings. On a pass through the cells, either skip
a position or take exactly one of its spellings in full. After
projection to characters, the score can match parts of that spelling.
-/

namespace EquiSymbol.ReadingReach
variable {α : Type*}

/-- All previous answers survive by skipping this cell. The same old
frontier is used for every alternative. -/
def advance (before cell : Set (List α)) : Set (List α) :=
  {w | w ∈ before ∨ ∃ x ∈ before, ∃ y ∈ cell, w = x ++ y}

def answers (page : List (Set (List α))) : Set (List α) :=
  page.foldl advance {[]}

theorem last_cell (page : List (Set (List α))) (cell : Set (List α)) (w : List α) :
    w ∈ answers (page ++ [cell]) ↔
      w ∈ answers page ∨ ∃ x ∈ answers page, ∃ y ∈ cell, w = x ++ y := by
  unfold answers
  rw [List.foldl_append]
  rfl

theorem skip_all (page : List (Set (List α))) : ([] : List α) ∈ answers page := by
  have aux : ∀ (p : List (Set (List α))) (s : Set (List α)),
      ([] : List α) ∈ s → ([] : List α) ∈ p.foldl advance s := by
    intro p
    induction p with
    | nil => exact fun _ h => h
    | cons a _ ih =>
      intro s h
      exact ih _ (Or.inl h : ([] : List α) ∈ advance s a)
  exact aux page _ rfl

/-- Pruning prefixes irrelevant to the remaining target does not lose a
complete answer. This is the step used by the prefix bit mask. -/
def front (t : List α) (s : Set (List α)) : Set (List α) :=
  {x | x ∈ s ∧ ∃ rest, t = x ++ rest}

theorem prune_step (t : List α) (s cell : Set (List α)) :
    front t (advance (front t s) cell) = front t (advance s cell) := by
  apply Set.ext
  intro x
  constructor
  · rintro ⟨h,hx⟩
    refine ⟨?_,hx⟩
    rcases h with h | ⟨a,ha,b,hb,eq⟩
    · exact Or.inl h.1
    · exact Or.inr ⟨a,ha.1,b,hb,eq⟩
  · rintro ⟨h,rest,hx⟩
    refine ⟨?_,rest,hx⟩
    rcases h with h | ⟨a,ha,b,hb,eq⟩
    · exact Or.inl ⟨h,rest,hx⟩
    · refine Or.inr ⟨a,⟨ha,b ++ rest,?_⟩,b,hb,eq⟩
      rw [hx,eq,List.append_assoc]

theorem prune_all (t : List α) (page : List (Set (List α))) (s : Set (List α)) :
    page.foldl (fun z c => front t (advance z c)) (front t s) =
      front t (page.foldl advance s) := by
  induction page generalizing s with
  | nil => rfl
  | cons c q ih =>
    simp only [List.foldl_cons,prune_step]
    exact ih _

theorem exact_criterion (page : List (Set (List α))) (t : List α) :
    t ∈ page.foldl (fun z c => front t (advance z c)) (front t {[]}) ↔
      t ∈ answers page := by
  rw [prune_all]
  exact ⟨fun h => h.1, fun h => ⟨h,[],(List.append_nil _).symm⟩⟩

/-- An expanded cell may match as a subsequence but cannot emit a proper
nonempty prefix. -/
theorem indivisible (a b : α) :
    [a] ∉ answers [{[a,b]}] ∧ List.Sublist [a] [a,b] := by
  constructor
  · simp [answers,advance]
  · exact (List.nil_sublist [b]).cons₂ a

def Hits (s : Set (List α)) (t : List α) (k : ℕ) : Prop :=
  ∃ w ∈ s, ∃ y : List α, y.Sublist w ∧ y.Sublist t ∧ y.length = k

open scoped Classical in
noncomputable def best (s : Set (List α)) (t : List α) : ℕ :=
  Nat.findGreatest (Hits s t) t.length

theorem witness (p : List (Set (List α))) (t : List α) :
    Hits (answers p) t (best (answers p) t) := by
  classical
  exact Nat.findGreatest_spec (Nat.zero_le t.length)
    (show Hits (answers p) t 0 from
      ⟨[],skip_all p,[],List.nil_sublist _,List.nil_sublist _,rfl⟩)

theorem longest {s : Set (List α)} {t : List α} {k : ℕ} (h : Hits s t k) :
    k ≤ best s t := by
  classical
  apply Nat.le_findGreatest _ h
  rcases h with ⟨_,_,y,_,yt,rfl⟩
  exact yt.length_le

def split (s : Set (List α)) : Set (List α) := {v | ∃ w ∈ s, v.Sublist w}

theorem split_same (p : List (Set (List α))) (t : List α) :
    best (split (answers p)) t = best (answers p) t := by
  classical
  have same : Hits (split (answers p)) t = Hits (answers p) t := by
    funext k
    apply propext
    constructor
    · rintro ⟨v,⟨w,hw,vw⟩,y,yv,yt,len⟩
      exact ⟨w,hw,y,yv.trans vw,yt,len⟩
    · rintro ⟨w,hw,y,yw,yt,len⟩
      exact ⟨w,⟨w,hw,List.Sublist.refl _⟩,y,yw,yt,len⟩
  unfold best
  rw [same]

noncomputable def score (hits n m : ℕ) : ℝ := (2 * hits) / ((m : ℝ) + n)

theorem overlap_limit {s : Set (List α)} {t w y : List α}
    (ht : 0 < t.length) (hw : w ∈ s) (a : y.Sublist w) (b : y.Sublist t) :
    score y.length w.length t.length ≤ score (best s t) (best s t) t.length := by
  have le : y.length ≤ best s t := longest ⟨w,hw,y,a,b,rfl⟩
  have lo : (y.length : ℝ) ≤ best s t := by exact_mod_cast le
  have len : (y.length : ℝ) ≤ w.length := by exact_mod_cast a.length_le
  have pos : 0 < (t.length : ℝ) := by exact_mod_cast ht
  unfold score
  rw [div_le_div_iff (add_pos_of_pos_of_nonneg pos (Nat.cast_nonneg _))
     (add_pos_of_pos_of_nonneg pos (Nat.cast_nonneg _))]
  nlinarith [mul_le_mul_of_nonneg_right lo pos.le,
    mul_le_mul_of_nonneg_left len (Nat.cast_nonneg (α := ℝ) (best s t))]

/-- Attainment is for the relaxation that may split a returned spelling.
The same score is an upper bound for genuinely indivisible answers. -/
theorem sharp (p : List (Set (List α))) (t : List α) (ht : 0 < t.length) :
    ∃ u ∈ split (answers p), u.Sublist t ∧ u.length = best (answers p) t ∧
      ∀ v ∈ split (answers p), ∀ y : List α, y.Sublist v → y.Sublist t →
        score y.length v.length t.length ≤ score u.length u.length t.length := by
  obtain ⟨w,hw,u,uw,ut,h⟩ := witness p t
  refine ⟨u,⟨w,hw,uw⟩,ut,h,?_⟩
  intro v hv y yv yt
  rw [h, ← split_same p t]
  exact overlap_limit ht hv yv yt

end EquiSymbol.ReadingReach
