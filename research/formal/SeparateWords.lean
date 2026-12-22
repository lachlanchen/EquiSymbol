import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Two requests share the pixels of a photograph. A restricted decision must
supply a pair of rectangles with no positive-area intersection. The order
on addresses is part of the answer. Axes have unbounded real coordinates.
-/

noncomputable section
open Real
namespace EquiSymbol.SeparateWords

structure Box where
  left : ℝ
  right : ℝ
  top : ℝ
  bot : ℝ
  width : left < right
  height : top < bot

inductive Face
  | left | right | top | bot

def cut (a : Box) : Face → ℝ
  | .left => a.left
  | .right => -a.right
  | .top => a.top
  | .bot => -a.bot

def stop (b : Box) : Face → ℝ
  | .left => b.right
  | .right => -b.left
  | .top => b.bot
  | .bot => -b.top

def cross (a b : Box) :=
  max a.left b.left < min a.right b.right ∧
  max a.top b.top < min a.bot b.bot

theorem four (a b : Box) : ¬cross a b ↔ ∃ f, stop b f ≤ cut a f := by
  constructor
  · intro h
    by_cases hl : b.right ≤ a.left
    · exact ⟨.left, hl⟩
    by_cases hr : a.right ≤ b.left
    · exact ⟨.right, neg_le_neg hr⟩
    by_cases ht : b.bot ≤ a.top
    · exact ⟨.top, ht⟩
    by_cases hb : a.bot ≤ b.top
    · exact ⟨.bot, neg_le_neg hb⟩
    exact False.elim (h ⟨max_lt_iff.mpr
      ⟨lt_min a.width (not_le.mp hl), lt_min (not_le.mp hr) b.width⟩,
      max_lt_iff.mpr ⟨lt_min a.height (not_le.mp ht), lt_min (not_le.mp hb) b.height⟩⟩)
  · rintro ⟨f,h⟩ ⟨x,y⟩
    have h₁ := (max_lt_iff.mp x).1
    have h₂ := (max_lt_iff.mp x).2
    have h₃ := (max_lt_iff.mp y).1
    have h₄ := (max_lt_iff.mp y).2
    cases f with
    | left => exact (not_lt.mpr h) (lt_of_lt_of_le h₁ (min_le_right _ _))
    | right => exact (not_lt.mpr (neg_le_neg_iff.mp h)) (lt_of_lt_of_le h₂ (min_le_left _ _))
    | top => exact (not_lt.mpr h) (lt_of_lt_of_le h₃ (min_le_right _ _))
    | bot => exact (not_lt.mpr (neg_le_neg_iff.mp h)) (lt_of_lt_of_le h₄ (min_le_left _ _))

/-- A larger value or, among equals, an earlier raster address is preferred. -/
def ahead (y : ℕ → ℝ) (i j : ℕ) : Prop := y j < y i ∨ y j = y i ∧ i ≤ j

theorem refl (y : ℕ → ℝ) (i : ℕ) : ahead y i i := Or.inr ⟨rfl,le_rfl⟩

theorem total (y : ℕ → ℝ) (i j : ℕ) (h : ¬ahead y i j) : ahead y j i := by
  rcases lt_trichotomy (y i) (y j) with a|a|a
  · exact Or.inl a
  · exact Or.inr ⟨a,le_of_not_ge (fun e => h (Or.inr ⟨a.symm,e⟩))⟩
  · exact False.elim (h (Or.inl a))

theorem trans (y : ℕ → ℝ) {i j k : ℕ} (a : ahead y i j) (b : ahead y j k) :
    ahead y i k := by
  rcases a with a|⟨a,p⟩ <;> rcases b with b|⟨b,q⟩
  · exact Or.inl (b.trans a)
  · exact Or.inl (b.trans_lt a)
  · exact Or.inl (b.trans_eq a)
  · exact Or.inr ⟨b.trans a,p.trans q⟩

def best (y : ℕ → ℝ) (S : Set ℕ) (i : ℕ) := i ∈ S ∧ ∀ j ∈ S, ahead y i j

theorem single (y : ℕ → ℝ) (i : ℕ) : best y {i} i := by
  refine ⟨rfl, ?_⟩
  rintro j (h : j = i)
  exact h.symm ▸ refl y i

/-- Inductive invariant maintained in each sorted prefix. -/
theorem insert_best (y : ℕ → ℝ) (S : Set ℕ) (i k : ℕ)
    (h : best y S i) [Decidable (ahead y k i)] :
    best y (insert k S) (if ahead y k i then k else i) := by
  split
  · rename_i a
    refine ⟨Set.mem_insert k S,?_⟩
    intro j b
    rcases Set.mem_insert_iff.mp b with rfl|b
    · exact refl y _
    · exact trans y a (h.2 j b)
  · rename_i a
    refine ⟨Set.mem_insert_of_mem _ h.1,?_⟩
    intro j b
    rcases Set.mem_insert_iff.mp b with rfl|b
    · exact total y _ _ a
    · exact h.2 j b

/-- Pair order is descending total logit, ascending first site, ascending second site. -/
def beats (x y : ℕ → ℝ) (a b i j : ℕ) :=
  x i + y j ≤ x a + y b ∧ (x i + y j = x a + y b → a < i ∨ a = i ∧ b ≤ j)

theorem transfer (x y : ℕ → ℝ) {a b i j k : ℕ}
    (h : beats x y a b i k) (r : ahead y k j) : beats x y a b i j := by
  rcases h with ⟨h,h'⟩
  rcases r with u | ⟨e,v⟩
  · exact ⟨by linarith, by intro w; exfalso; linarith⟩
  · refine ⟨by linarith,?_⟩
    intro s
    rw [e] at s
    rcases h' s with win|⟨eq,le⟩
    · exact Or.inl win
    · exact Or.inr ⟨eq,le.trans v⟩

def leadSet (B : ℕ → Box) (J : Set ℕ) (i : ℕ) (f : Face) : Set ℕ :=
  {j | j ∈ J ∧ stop (B j) f ≤ cut (B i) f}

/-- Checking four prefix maxima per first rectangle proves the complete ordered optimum,
    even if both questions have ties. Empty prefixes impose no condition. -/
theorem certificate (B : ℕ → Box) (I J : Set ℕ) (x y : ℕ → ℝ) (a b : ℕ)
    (complete : ∀ i ∈ I, ∀ f, (leadSet B J i f).Nonempty →
        ∃ k, best y (leadSet B J i f) k) :
    (∀ i ∈ I, ∀ j ∈ J, ¬cross (B i) (B j) → beats x y a b i j) ↔
    (∀ i ∈ I, ∀ f k, best y (leadSet B J i f) k → beats x y a b i k) := by
  constructor
  · intro test i hi f k h
    exact test i hi k h.1.1 ((four _ _).mpr ⟨f,h.1.2⟩)
  · intro check i hi j hj ok
    obtain ⟨f,g⟩ := (four _ _).mp ok
    have member : j ∈ leadSet B J i f := ⟨hj,g⟩
    obtain ⟨k,hk⟩ := complete i hi f ⟨j,member⟩
    exact transfer x y (check i hi f k hk) (hk.2 j member)

theorem impossible (B : ℕ → Box) (I J : Set ℕ) :
    (∀ i ∈ I, ∀ j ∈ J, cross (B i) (B j)) ↔
    (∀ i ∈ I, ∀ f, ¬(leadSet B J i f).Nonempty) := by
  constructor
  · rintro h i hi f ⟨j,hj,g⟩
    exact ((four _ _).mpr ⟨f,g⟩) (h i hi j hj)
  · intro h i hi j hj
    by_contra hc
    obtain ⟨f,g⟩ := (four _ _).mp hc
    exact h i hi f ⟨j,hj,g⟩

theorem independent (x y : ℕ → ℝ) {a b i j : ℕ}
    (u : ahead x a i) (v : ahead y b j) :
    beats x y a b i j := by
  have g : x i ≤ x a := u.elim le_of_lt (fun h => h.1.le)
  have k : y j ≤ y b := v.elim le_of_lt (fun h => h.1.le)
  refine ⟨add_le_add g k,?_⟩
  intro e
  rcases u with s|⟨_,ai⟩
  · exfalso; linarith
  rcases v with t|⟨_,bj⟩
  · exfalso; linarith
  rcases ai.eq_or_lt with z|z
  · exact Or.inr ⟨z,bj⟩
  · exact Or.inl z

theorem product_test (r s t u scale : ℝ) (p : 0 < scale) :
    exp r * exp s / scale ≤ exp t * exp u / scale ↔ r + s ≤ t + u := by
  rw [div_le_div_iff p p, mul_le_mul_right p, ← exp_add, ← exp_add, exp_le_exp]

/-- If both disjoint predictions pass the half-hull test for one and the same
    printed region T, each covers exactly half its area with no hull excess. -/
theorem no_room (T x y X Y : ℝ) (cover : x+y ≤ T)
    (hx : T ≤ X) (hy : T ≤ Y) (first : X ≤ 2*x) (second : Y ≤ 2*y) :
    X=T ∧ Y=T ∧ 2*x=T ∧ 2*y=T ∧ x+y=T := by
  exact ⟨by linarith,by linarith,by linarith,by linarith,by linarith⟩

theorem margin (T x y X Y : ℝ) (cover : x+y ≤ T)
    (hx : T ≤ X) (hy : T ≤ Y) (first : X < 2*x) :
    2*y < Y := by linarith

/-- Under positive separation the overlap test cannot award strict double credit.
    At equality, two adjacent half-width crops achieve both hits. -/
theorem boundary :
    ∃ T x y X Y : ℝ, 0<T ∧ x+y≤T ∧ T≤X ∧ T≤Y ∧ X≤2*x ∧ Y≤2*y :=
  ⟨2,1,1,2,2,by norm_num⟩

end EquiSymbol.SeparateWords
