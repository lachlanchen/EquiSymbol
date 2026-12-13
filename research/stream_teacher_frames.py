"""Local frame distillation. No titles from any dictionary or assessment enter teacher prompts."""

from __future__ import annotations
from collections import Counter
import itertools
from pathlib import Path
import re
import time
import sys
from radial.stream_visual_slots import ROOT, REV, PIN
from radial.stream_partner import Partner, CONTENT, OPEN, CLOSE, STOPS
from radial.stream_raster import Tiles
from research.stream_exam_kit import save_rows
from research.stream_legend import write, sha
from research.stream_runtime import job
from research.stream_question_transfer import PUB, HOME, PANEL, POLICY

SELECTION = "dfa52984da83f2e97e51fa1859b736ab4c1a20dd0bc7503230a0d34c94902650"
REG = "dbaa73e34f23e787e89e140ecd7e07bd61407d86fa31851e169cb0a2d30d2f50"
FIX = PUB / "teacher.md"
REPORT = PUB / "frames.json"
RAW = HOME / "teacher.jsonl.gz"
ACCEPT = HOME / "frames.json"
GROUPS = ("character", "origin", "define", "printed", "first", "second")
SYSTEM = (
    "Act as one person asking a language question. Output the user's question only, on one line in English. No solution, commentary or label. Keep the exact stand-in ZUNPI in place of the unknown name, once.",
    "请扮演一位想查字典的人，只输出一句自然的中文提问，写在一行内。不解答，不加标题和提示语。查询对象用大写的 ZUNPI 占位，必须原样且只出现一次。",
)
TASKS = (
    (
        "ZUNPI stands for one Chinese character. Ask how the character evolved and request pictures from two periods of writing, its pronunciation, meaning and current form.",
        "ZUNPI is an English word. Ask about its roots and where it came from.",
        "Ask for a dictionary definition of the term ZUNPI.",
        "You have a book fragment. Ask for a quotation concerning ZUNPI with an image of the original type.",
        "Mention the two entries ZUNPI and RELVI in that order exactly once each. Ask about the first entry. Use the word 'first' for your choice.",
        "Mention the two entries ZUNPI and RELVI in that order exactly once each. Ask about the second entry. Use the word 'second' for your choice.",
    ),
    (
        "ZUNPI代表单个汉字。想知道这个字的演变、读音、现代写法和含义，要求配两种时期的字形图片。",
        "ZUNPI代表一个英文单词，问它的词根、来源和历史。",
        "查一下ZUNPI的词义和字典释义。",
        "翻到一页书，希望摘录跟ZUNPI有关的原话，附上原书字形。",
        "先提到ZUNPI、再提到RELVI，两个查阅对象各提一次。再请人解释其中前一个，明确用“前一个”指代。",
        "先提到ZUNPI、再提到RELVI，两个查阅对象各提一次。再请人解释其中后一个，明确用“后一个”指代。",
    ),
)
VOICES = (
    (
        "a curious schoolchild",
        "a friend texting on a phone",
        "a museum visitor",
        "a language learner",
        "a librarian helping a reader",
        "a teacher preparing a short lesson",
        "a hurried parent",
        "an amateur researching a family letter",
    ),
    (
        "好奇的孩子",
        "跟朋友发消息的人",
        "博物馆参观者",
        "外国留学生",
        "帮读者找资料的图书管理员",
        "备课的语文老师",
        "赶时间的家长",
        "整理旧家书的人",
    ),
)
TWISTS = (
    (
        "Use a brief search query.",
        "Use everyday speech and no quotation marks.",
        "Start with your request, then name the subject.",
        "Start directly with the name.",
        "Use an indirect question and an explanation of why you ask.",
        "Speak in the first person, casually.",
        "Use a polite request, avoiding quotes.",
        "Use a different sentence structure, as in a voice note.",
    ),
    (
        "像搜索框内的短语。",
        "口语，不加引号和空格。",
        "查阅对象稍后提到，先说要做什么。",
        "查阅对象直接放在开头。",
        "用间接问法，交待一下缘由。",
        "用第一人称，随和自然。",
        "礼貌委婉，不加引号和空格。",
        "像语音输入那样，换个句式，可以有语气词。",
    ),
)
ASK = ("Speaking as {}. {} {}", "身份是{}。{}{}")
SEED = 953177
BATCH = 64
MAX = 96
A = "ZUNPI"
B = "RELVI"
REJECT = (
    "\x60\x60\x60",
    "<|",
    "|>",
    "placeholder",
    "stand-in",
    "instead of",
    "answer:",
    "question:",
    "here is ",
    "here's ",
    "占位",
    "回答：",
    "问题：",
    "提问：",
    "zunpi代表",
    "例如：",
    "\ufffd",
)
META = (
    "a question:",
    "system:",
    "user:",
    "assistant:",
    "1.",
    "1、",
    "请扮演",
    "作为一名",
    "作为一个",
    "答：",
    "问：",
)


def prompts():
    for z, g, v, t in itertools.product(range(2), range(6), range(8), range(8)):
        s = ASK[z].format(VOICES[z][v], TASKS[z][g], TWISTS[z][t])
        yield (
            (z, g, v, t),
            f"<|im_start|>system\n{SYSTEM[z]}<|im_end|>\n<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n",
        )


def screen(z, g, text, ended):
    s = text.strip()
    if not ended:
        return "cap"
    if not s.isprintable() or not (7 <= len(s) <= 220):
        return "format"
    if s.lower().startswith(META) or any(t in s.lower() for t in REJECT):
        return "meta"
    en = s.casefold()
    if (
        s.count(A) != 1
        or s.count(B) != int(g >= 4)
        or en.count(A.lower()) != 1
        or en.count(B.lower()) != int(g >= 4)
    ):
        return "holes"
    if re.search(r"[a-zA-Z0-9](?:ZUNPI|RELVI)|(?:ZUNPI|RELVI)[a-zA-Z0-9]", s):
        return "joined"
    other = s.replace(A, "").replace(B, "")
    han = len(re.findall("[\u3400-\u9fff]", other))
    latin = len(re.findall("[a-zA-Z]", other))
    if (z == 1 and han < 4) or (z == 0 and (han > 2 or latin < 8)):
        return "language"
    if g >= 4:
        first, last = (("first", "second"), ("前", "后"))[z]
        want, exclude = (first, last) if g == 4 else (last, first)
        tail = en[en.index(B.lower()) + len(B) :]
        if s.index(A) > s.index(B) or want not in tail or exclude in tail:
            return "reference"
    return "accepted"


def frames(rows):
    used = set()
    selected = []
    stats = Counter()
    sizes = Counter()
    for row in rows:
        z, g, v, t, _ = row["index"]
        s = row["text"].strip()
        why = screen(z, g, s, row["stop"] in STOPS)
        key = (z, g, s)
        if why == "accepted":
            if key in used:
                why = "duplicate"
            else:
                used.add(key)
                selected.append(dict(index=row["index"], frame=s))
                sizes[f"{z}-{GROUPS[g]}"] += 1
        stats[why] += 1
    return selected, dict(stats), dict(sizes)


def pins():
    assert sha(PANEL) == SELECTION and sha(FIX) == REG and sha(PUB / "plan.md") == POLICY
    return {
        str(p): sha(p)
        for p in [
            PANEL,
            FIX,
            PUB / "plan.md",
            "research/stream_teacher_frames.py",
            "research/stream_runtime.py",
            "research/stream_exam_kit.py",
            "radial/stream_partner.py",
            "radial/stream_visual_slots.py",
        ]
    }


def main(pin):
    import torch
    from tokenizers import Tokenizer
    from transformers import __version__ as version

    assert not REPORT.exists() and not RAW.exists() and not ACCEPT.exists()
    assert sha(__file__) == pin
    begin = time.perf_counter()
    bindings = pins()
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    n, d = map(int, (cg / "cpu.max").read_text().split())
    assert (
        n <= 2 * d
        and int((cg / "memory.max").read_text()) <= 16 * 2**30
        and not int((cg / "memory.swap.max").read_text())
    )
    with job(0.78), torch.inference_mode():
        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name()
        torch.manual_seed(SEED)
        partner = Partner.load(Tiles.load(), device="cuda")
        tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
        ordered = []
        for index, cmd in prompts():
            ids = tok.encode(cmd, add_special_tokens=False).ids
            assert ids.count(OPEN) == 3 and ids.count(CLOSE) == 2
            ordered.extend((len(ids), index + (i,), ids) for i in range(16))
        ordered.sort()
        assert len(ordered) == 12288
        rows = []
        timer = time.perf_counter()
        for i in range(0, len(ordered), BATCH):
            sub = ordered[i : i + BATCH]
            w = sub[-1][0]
            seq = torch.tensor([[CONTENT] * (w - width) + q for width, _, q in sub], device="cuda")
            assert not any(CONTENT in ids for _, _, ids in sub)
            out = partner.net.generate(
                input_ids=seq,
                attention_mask=(seq != CONTENT).long(),
                max_new_tokens=MAX,
                do_sample=True,
                top_p=0.93,
                top_k=0,
                temperature=0.95,
                repetition_penalty=1.0,
                use_cache=True,
                pad_token_id=CONTENT,
                eos_token_id=list(STOPS),
            )
            for (_width, index, q), raw in zip(sub, out[:, w:].tolist(), strict=True):
                k = next((r for r, t in enumerate(raw) if t in STOPS), len(raw))
                stop = None if k == len(raw) else raw[k]
                assert stop is not None or len(raw) == MAX
                rows.append(
                    dict(
                        index=index,
                        prompt=q,
                        reply=raw[: k + 1],
                        stop=stop,
                        text=tok.decode(raw[:k], skip_special_tokens=False),
                    )
                )
            if i == 0 or (i + BATCH) % (BATCH * 8) == 0:
                print(
                    "generated",
                    len(rows),
                    "seconds",
                    round(time.perf_counter() - timer, 2),
                    "GPU MiB",
                    torch.cuda.max_memory_allocated() // 2**20,
                    flush=True,
                )
        elapsed = time.perf_counter() - timer
        assert pins() == bindings
        rows.sort(key=lambda t: t["index"])
        digest = save_rows(RAW, rows)
        selected, stats, sizes = frames(rows)
        write(ACCEPT, selected)
        ready = len(sizes) == 12 and min(sizes.values()) >= 16
        summary = dict(
            revision=REV,
            assets=PIN,
            code=bindings,
            teacher=partner.model_parameters,
            vision_unneeded=partner.visual_parameters,
            torch=torch.__version__,
            transformers=version,
            method="Qwen3-VL-2B-Instruct, text only",
            ready=ready,
            seed=SEED,
            count=len(rows),
            per_cell=sizes,
            counts=stats,
            raw=digest,
            frames=sha(ACCEPT),
            sample_tokens=sum(len(t["reply"]) for t in rows),
            seconds=elapsed,
            total_s=time.perf_counter() - begin,
            peak_gpu_bytes=torch.cuda.max_memory_allocated(),
            memory_peak=int((cg / "memory.peak").read_text()),
            swap=int((cg / "memory.swap.peak").read_text()),
        )
        assert summary["peak_gpu_bytes"] < 19 * 2**30 and not summary["swap"]
        write(REPORT, summary)
        print(sha(REPORT), ready, sizes, stats)
        if not ready:
            raise RuntimeError("Insufficient original frames")


if __name__ == "__main__":
    main(sys.argv[1])
