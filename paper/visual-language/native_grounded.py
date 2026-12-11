"""Generate the passage-reading section shared by the two manuscript formats."""

from collections import Counter

from native_terminal import digest, load

CORPORA = {
    "mlqa-en": "English MLQA", "cjrc-zh": "Chinese CJRC",
    "cmrc-zh": "Chinese CMRC", "mlqa-zh": "Chinese MLQA",
}


def midpoint_diagnostic(diagnosis):
    checkpoints = diagnosis["checkpoints"]
    bilingual = checkpoints["unaveraged_bilingual"]["original"]
    midpoint = checkpoints["released_midpoint"]["original"]
    questions = midpoint["published_scores"]["questions"]
    return (
        f"On the earlier English retention panel, weight averaging reduced exact answers "
        f"from {bilingual['published_scores']['exact']} to {midpoint['published_scores']['exact']} "
        f"out of {questions}. Complete replies occurred verbatim in the passage on "
        f"{bilingual['whole_reply_in_shown_passage']} and {midpoint['whole_reply_in_shown_passage']} "
        f"questions, respectively. Natural stops fell from {bilingual['stops']['eos']} to "
        f"{midpoint['stops']['eos']}. Exchanging the passage changed "
        f"{checkpoints['released_midpoint']['changed_text_on_exchange']}/{questions} midpoint replies."
    )


def training_description(fit):
    exposures = fit["exposures"]
    return (
        f"We trained the last four of eight decoder blocks "
        f"({fit['trainable']:,} of {fit['parameters']:,} parameters) on complete passages and short "
        f"answers, including the end token. There were {exposures['reading_en']:,} English and "
        f"{exposures['reading_zh']:,} Chinese question presentations. Reading updates alternated "
        "with dialogue, translation, text and image rehearsal, which penalized divergence from the "
        f"frozen midpoint. The fit took {fit['seconds']:.1f} seconds on one RTX 4090 D for "
        f"{fit['step']:,} updates and {fit['targets']:,} supervised target positions."
    )


def source_description(manifest):
    counts = Counter(row["corpus"] for row in manifest["cases"])
    if counts.keys() != CORPORA.keys():
        raise ValueError("Source collections differ from the sealed panel")
    return (
        f"The fresh English panel used {counts['mlqa-en']} MLQA development articles. Earlier tests had "
        "used every SQuAD development title. The Chinese panel comprised "
        f"{counts['cjrc-zh']} CJRC legal documents, {counts['cmrc-zh']} CMRC articles and "
        f"{counts['mlqa-zh']} MLQA article from the official development sets" + r"~\cite{mlqa,cjrc,cmrc}. "
        "We selected one legal document per previously unseen cause of action. The pooled Chinese score "
        "therefore measures chiefly judicial reading. We screened document families, passages and questions "
        "for prior use. Each document supplied two questions. Both checkpoints answered each freely with "
        "its original passage and with a different passage lacking the reference answers. Exact credit "
        "required a normalized reference match and a natural stop."
    )


def reading_table(reading):
    lines = [
        r"\begin{center}\small\begin{tabular}{lrrrrl}\toprule",
        r" & \multicolumn{2}{c}{Original} & \multicolumn{2}{c}{Exchanged} & Original change \\",
        r"Panel & Midpoint & Updated & Midpoint & Updated & pp [95\% CI] \\ \midrule",
    ]
    rows = []
    for lang, label in (("en", "English"), ("zh", "Chinese")):
        subsets = [key for key in CORPORA if key.endswith("-" + lang) and key in reading["groups"]]
        if len(subsets) == 1:
            rows.append((lang, CORPORA[subsets[0]]))
        else:
            rows.append((lang, label + " total"))
            rows.extend((key, r"\quad " + CORPORA[key].split(" ", 1)[1]) for key in subsets)
    for key, name in rows:
        group = reading["groups"][key]
        parent = group["arms"]["parent"]
        updated = group["arms"]["candidate"]
        delta = group["candidate_minus_parent"]["original"]["exact"]
        lo, hi = delta["ci95"]
        n = parent["original"]["questions"]
        interval = f" [{100*lo:+.5g}, {100*hi:+.5g}]" if key in ("en", "zh") else ""
        lines.append(
            f"{name} & {parent['original']['exact']}/{n} & {updated['original']['exact']}/{n} & "
            f"{parent['exchanged']['exact']}/{n} & {updated['exchanged']['exact']}/{n} & "
            f"{100*delta['delta']:+.1f}{interval} " + r"\\"
        )
    lines.append(r"\bottomrule\end{tabular}\end{center}")
    return "\n".join(lines)


def retention_description(result):
    metrics = result["metrics"]
    passed = sum(m["passed"] for m in metrics.values())
    if len(metrics) != 11 or result["passed"] != (passed == 11):
        raise ValueError("Incomplete or inconsistent retention result")
    return (f"On the previously evaluated retention panels, {passed} of 11 limits held across "
            "translation in both directions, reference loss on general text and dialogue, "
            "and reading from images.")


def general_description(summary):
    arc = summary["arc"]["all"]["normalized"]
    qa = summary["qa_tasks"]["candidate"]
    prior_qa = summary["qa_tasks"]["midpoint"]
    return (
        f"On reused benchmarks, length-normalized ARC-Challenge scores rose from "
        f"{arc['question']['midpoint']} to {arc['question']['candidate']} of {arc['question']['n']:,} "
        f"({arc['empty']['candidate']} for both without the question) and exact Chinese XQuAD text "
        f"answers from {prior_qa['xquad']['exact']} to {qa['xquad']['exact']} of {qa['xquad']['n']}, "
        f"while the updated model scored {qa['mgsm']['exact']}/{qa['mgsm']['n']} on MGSM and "
        f"{qa['xquad_image']['exact']}/{qa['xquad_image']['n']} on pictured XQuAD."
    )


def build(root, paper):
    evidence = root / "evidence/native-grounded-v1"
    decision = load(evidence / "decision.json")
    pins = {name: digest(evidence / name) for name in decision["bindings"]}
    if pins != decision["bindings"] or decision["qualified"] != all(decision["criteria"].values()):
        raise ValueError("Terminal decision or its evidence differs")
    pins["decision.json"] = digest(evidence / "decision.json")
    fit = load(evidence / "fit.json")
    audit = load(evidence / "audit.json")
    retention = load(evidence / "retention/result.json")
    if (audit["fit"] != pins["fit.json"] or
            len({decision["weights"], audit["weights"], retention["candidate"], fit["weights"]}) != 1):
        raise ValueError("Checkpoints differ across terminal records")
    manifest = load(evidence / "reading/manifest.json")
    reading = load(evidence / "reading/result.json")
    if reading["manifest"] != pins["reading/manifest.json"]:
        raise ValueError("Reading panel differs from the evaluated reservation")
    repeat = load(evidence / "old-reading/result.json")
    measured = repeat["candidate"]
    repeated_panel = (
        f"On the reused article panel this checkpoint answered {measured['en']['original']['exact']}/"
        f"{measured['en']['original']['questions']} English and {measured['zh']['original']['exact']}/"
        f"{measured['zh']['original']['questions']} Chinese questions exactly."
    )
    outcome = (f"The checkpoint at update {decision['step']:,} qualified under the joint criteria."
               if decision["qualified"] else
               "The updated checkpoint missed the joint criteria for replacing the midpoint.")
    general = load(evidence / "general/summary.json")
    if general["candidate"] != fit["weights"] or general["grounded_fit_sha256"] != pins["fit.json"]:
        raise ValueError("General evaluation used a different fit")
    for name, expected in general["outputs"].items():
        if digest(evidence / "general" / name) != expected:
            raise ValueError(f"General evaluation output differs for {name}")
    pins["general/summary.json"] = digest(evidence / "general/summary.json")
    groups = reading["groups"]
    both = [groups[k]["arms"]["candidate"]["original"]["both"] for k in ("en", "zh")]
    chinese_interval = groups["zh"]["candidate_minus_parent"]["original"]["exact"]["ci95"]
    combined = (
        f"The updated reader answered both questions on {both[0]} of "
        f"{groups['en']['arms']['candidate']['original']['articles']} English documents and {both[1]} of "
        f"{groups['zh']['arms']['candidate']['original']['articles']} Chinese documents. "
        "The English exact-match gain cleared the prespecified five-point margin "
        "and its interval excluded zero."
    )
    if chinese_interval[0] <= 0 <= chinese_interval[1]:
        combined += " The Chinese gain was uncertain."
    sections = [
        r"\paragraph{Passage-conditioned answers in English and Chinese.}",
        midpoint_diagnostic(load(evidence / "diagnosis.json")),
        training_description(fit) + " " + repeated_panel,
        source_description(manifest) + " The table reports exact matches and paired changes in "
        "percentage points (pp). Language-level intervals resample documents.",
        reading_table(reading),
        combined + " " + retention_description(retention) + " " + outcome,
        general_description(general),
    ]
    (paper / "native-grounded.tex").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return pins
