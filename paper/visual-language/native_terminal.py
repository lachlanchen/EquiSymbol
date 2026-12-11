"""Build the independent native training section from the selected checkpoint and grades."""
import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_evaluation_bindings(root, score):
    for name, expected in score["bindings"].items():
        source = root / name
        if score["stage"] == "balanced" and name == "models/native-glyph/release.json":
            # The deployment pointer can move. The evaluation signed these exact bytes.
            source = root / "evidence/native-balanced-v1/deployed-release.json"
        if digest(source) != expected:
            raise ValueError(f"Native result differs for {source}")


def build(root):
    native = root / "evidence/native-glyph-v1"
    evaluation = native / "terminal/release-evaluation.json"
    if not evaluation.exists():
        return None
    score = load(evaluation)
    verify_evaluation_bindings(root, score)
    base = load(native / "terminal/training.json")
    parallel = load(root / "evidence/native-parallel-v1/selection.json")
    packing = load(root / "evidence/native-parallel-v1/packing-check.json")
    reading = load(native / "source-copy/selection.json")
    choice = {"base":"base training", "candidate":"human conversation",
              "source-copy":"source copying", "parallel":"bilingual continuation",
              "balanced":"the fixed midpoint of the conversation and bilingual checkpoints"}[score["stage"]]
    human = base["human"]
    cross, english, chinese = [human[k] for k in ("crosswoz","oasst_en","oasst_zh")]
    test = score["science"]
    science = test["normalized"]
    questions = score["questions"]
    q = lambda name: f"{questions[name]['exact']}/{questions[name]['n']}"
    text = [
        r"\paragraph{Native training and transfer.}",
        f"The base model saw {base['base']['targets']:,} target "
        f"positions over {base['base']['step']:,} updates, including repeats. Training took {base['base']['active_seconds']/3600:.2f} "
        f"hours on one RTX 4090 D. Subsequent stages examined human conversation, source copying and "
        f"complete bilingual examples. The checkpoint evaluated here came from {choice} at {score['step']:,} cumulative updates.",
        "",
        f"Before the subsequent bilingual test, 12,000 updates on human conversation changed mean reference "
        f"loss from {english['base_nats']:.2f} to {english['candidate_nats']:.2f} nats per token on "
        f"{english['held_trees']} held English conversation trees and from {cross['base_nats']:.2f} to "
        f"{cross['candidate_nats']:.2f} on {cross['held_trees']} held Chinese travel dialogues. On "
        f"{chinese['held_trees']} general Chinese conversation trees, loss rose from {chinese['base_nats']:.2f} "
        f"to {chinese['candidate_nats']:.2f}. In the first fixed travel-dialogue example the requested "
        "admission price was 40 yuan. The model answered that admission was free.",
        "",
        f"On all {test['n']:,} ARC-Challenge test questions, the earlier {score['stage']} checkpoint selected "
        f"{science['correct']} correct alternatives with character-length normalization. Removing the question "
        f"gave {science['without_question']} correct. Uniform guessing has an expected accuracy of "
        f"{100*test['chance']:.1f}\\%. On the free-generation ARC subset it returned the exact option on "
        f"{q('arc')} questions. It answered {q('mgsm')} arithmetic and {q('xquad')} Chinese text-reading questions "
        f"exactly. On photographed Chinese passages it answered {q('xquad_image')} exactly. The exposure "
        "audit above applies to interpreting the reading panel.",
        "",
        f"The bilingual continuation used both translation directions of {packing['rows']:,} English--Chinese "
        "pairs. The source check retained 64 OPUS-100 and 64 FLORES-101 pairs after comparison with training "
        "records. The table gives mean sentence character $F_2$ from free generation and the paired change interval. "
        "Both languages use the same model. Each source was available in full within the registered window.",
        r"\begin{center}\small\begin{tabular}{llrrl}\toprule",
        r"Collection & Target & Before & After & 95\% change interval \\ \midrule",
    ]
    for corpus, label in (("opus","OPUS"),("flores","FLORES")):
        for language, target in (("en","English"),("zh","Chinese")):
            tag = f"{corpus}/{language}"
            before, after = [parallel["translation"][arm][tag]["chrf"] for arm in ("parent","candidate")]
            low,high = parallel["paired"][tag]["ci95"]
            text.append(f"{label} & {target} & {before:.3f} & {after:.3f} & [{low:+.3f}, {high:+.3f}] " + r"\\")
    text.extend([r"\bottomrule\end{tabular}\end{center}",
                 "The source-copy intervention "+("met" if reading["qualified"] else "missed")+
                 " its paired article-reading and transfer criteria. The bilingual continuation "+
                 ("met" if parallel["qualified"] else "missed")+" its translation and retention criteria. "
                 "These comparisons were used to select the released checkpoint. ARC was scored separately."])
    balanced_path=root/"evidence/native-balanced-v1/selection.json"
    if balanced_path.is_file():
        result=load(balanced_path)
        chinese_change=parallel["general"]["candidate"]["means"]["oasst_zh"]-parallel["general"]["parent"]["means"]["oasst_zh"]
        text.extend(["",f"The full update increased loss on general Chinese conversation by {chinese_change:.3f} nats "
                    "per token, above the registered 0.15 allowance. We then fixed one arithmetic midpoint "
                    "between the two checkpoints. Its float32 mean was rounded to bfloat16 before inference. "
                    "We excluded both sides of every prior translation test pair, screened the remaining "
                    "sentences against training and evaluated the new reserve in both directions."])
        for corpus,label in (("opus","OPUS"),("flores","FLORES")):
            changes=[result["paired"][corpus+"/"+lang] for lang in ("zh","en")]
            counts=result["translation"]["midpoint"][corpus+"/zh"]["n"]
            text.append(f"On {counts} fresh {label} pairs, the mean character $F_2$ changes into Chinese and English "
                        f"were {changes[0]['delta']:+.3f} and {changes[1]['delta']:+.3f}, respectively.")
        text.append("The midpoint "+("met" if result["qualified"] else "missed")+" the prospective joint criterion. "
                    "Its visual, dialogue and article retention measures reuse the earlier development panels.")
        for lang,label in (("en","English"),("zh","Chinese")):
            original=result["articles"][lang]["original"];swap=result["articles"][lang]["exchanged"]
            text.append(f"On {original['questions']} {label} questions in that retention panel, "
                        f"the midpoint gave {original['exact']} exact answers. With the passage exchanged, "
                        f"it gave {swap['exact']} exact answers to the same questions.")
    (Path(__file__).parent / "native-terminal.tex").write_text("\n".join(text)+"\n")
    return digest(evaluation)
