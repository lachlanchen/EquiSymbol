import Mathlib.Data.List.Basic

/-!
An observer can condition the next question and the decision to keep a
branch on the latest display. A committed snapshot excludes workspace,
which is deliberately allowed to change after a cancelled answer.
-/
namespace EquiSymbol.NotebookReplay

variable {S W Q A : Type}

/-- Digests, stops and visible errors can all be part of A. No clocks are observed. -/
inductive Session (Q A : Type) where
  | done
  | ask (q : Q) (keep : A → Bool) (next : A → Session Q A)

def plain (read : S → Q → A × S) : Session Q A → S → List A × S
  | .done, s => ([], s)
  | .ask q keep next, s =>
    let a := read s q
    let r := plain read (next a.1) (if keep a.1 then a.2 else s)
    (a.1 :: r.1, r.2)

/-- The scratch state survives even when the client refuses to commit. -/
def shared (run : W → S → Q → (A × S) × W) :
    Session Q A → W → S → List A × S
  | .done, _, s => ([], s)
  | .ask q keep next, w, s =>
    let a := run w s q
    let r := shared run (next a.1.1) a.2 (if keep a.1.1 then a.1.2 else s)
    (a.1.1 :: r.1, r.2)

variable (run : W → S → Q → (A × S) × W) (read : S → Q → A × S)
variable (agrees : ∀ w s q, (run w s q).1 = read s q)

include agrees in
theorem adaptive (program : Session Q A) (w : W) (s : S) :
    shared run program w s = plain read program s := by
  induction program generalizing w s with
  | done => rfl
  | ask q keep next ih =>
    simp only [shared, plain, agrees, ih]

include agrees in
theorem no_prior_user (program : Session Q A) (u v : W) (s : S) :
    shared run program u s = shared run program v s := by
  rw [adaptive run read agrees, adaptive run read agrees]

include agrees in
theorem cancel_then_resume (q : Q) (next : A → Session Q A) (s : S) (w : W) :
    shared run (.ask q (fun _ => false) next) w s =
      ((read s q).1 :: (plain read (next (read s q).1) s).1,
        (plain read (next (read s q).1) s).2) := by
  rw [adaptive run read agrees]
  simp [plain]

/-- Necessity for certification over all clients. A one-turn client can
retain the complete resulting branch, even with zero follow-up questions. -/
theorem one_step_iff :
    (∀ w s q, (run w s q).1 = read s q) ↔
      ∀ (p : Session Q A) w s, shared run p w s = plain read p s := by
  constructor
  · intro h
    exact adaptive run read h
  · intro h w s q
    have e := h (.ask q (fun _ => true) (fun _ => .done)) w s
    simp [shared, plain] at e
    exact Prod.ext e.1 e.2

theorem extent (n : Nat) (hn : 1 ≤ n) (hcap : n ≤ 6144 + 512) :
    let k := ((n-1)/128 + 1)*128
    n ≤ k ∧ k < n+128 ∧ k ≤ 6656 ∧ k/128 = (n+127)/128 := by
  dsimp
  omega

end EquiSymbol.NotebookReplay
