"""Publish the measured model cards and the bilingual study summary."""
import json
from pathlib import Path


def read(p):
    return json.loads(Path(p).read_text())


def main():
    sp="evidence/tenfold/"; dp="evidence/tenfold-dialogue/"
    s=read(sp+"result.json"); d=read(dp+"result.json"); batches=read(sp+"downloads.json")
    raw=read(sp+"measurements.json"); ext=read(sp+"external.json")["models"]
    df=read(dp+"fit.json"); cpu=read(sp+"cpu.json"); audit=read(sp+"recount.json")
    sel=s["selected"]; sw=s["models"][sel]; ref=s["models"]["reference"]
    scratch=read(sp+"scratch-fit.json"); end=read(sp+sel+"-fit.json")
    def ci(x):return f"{x['delta']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}]"
    parts=audit["parameters_by_component"]
    p=raw["arms"][sel]["parameters"]; full=raw["arms"]["reference"]["parameters"]
    n=df["final"]["parameters"]; old=df["teacher_parameters"]
    nm={"scratch":"scratch, seed 1","scratch2":"scratch, seed 2","scratch3":"scratch, seed 3","flat":"factorized flat",
        "reference":"reference","largeflat":"same original blocks, flat","capacity":"matched original size, flat","minimind":"MiniMind-3 full-SFT",
        "extra":"extra hard labels","distill":"extra distillation"}
    hh=["# Tenfold parameter compression","","[Research report](../paper/tenfold.pdf) · [中文](tenfold.zh.md) · [Live story model](https://lachlan.lazying.art/EquiSymbol/?model=micro)","",
        f"EquiSymbol Micro stores **{p:,}** learned scalars, compared with **{full:,}** in the original model ({full/p:.2f}×). On {s['n_stories']} new stories it used {sw['stories']['bits_per_byte']:.4f} bits per UTF-8 byte, compared with {ref['stories']['bits_per_byte']:.4f} for the reference. The registered joint near-parity test **{'passed' if sw['both_primary_gates'] else 'failed'}**. The standalone checkpoint was selected by development loss ({nm[sel]}).","",
        "| Model | Parameters | Story bits/byte ↓ | Wiki bits/byte ↓ | Both forced choices | Both free answers |","|---|---:|---:|---:|---:|---:|"]
    for k in ["reference","largeflat","capacity","minimind","scratch","scratch2","scratch3","flat","extra","distill"]:
        z=s["models"][k]; f=z["facts"]["all"]
        hh.append(f"| {nm[k]} | {raw['arms'][k]['parameters']:,} | {z['stories']['bits_per_byte']:.4f} | {z['wiki']['bits_per_byte']:.3f} | {f['choice']['both']}/48 | {f['greedy']['both']}/48 |")
    hh += ["",f"Selected minus reference, paired 95% intervals: story bits/byte {ci(sw['stories'])}, WikiText-2 bits/byte {ci(sw['wiki'])}, and both-correct free answers {ci(sw['free_pairs'])} (fraction of pairs). The strict limits were +0.010 bits/byte and −0.05 on free answers. Using the older +0.050 story allowance gives a {'pass' if sw['historical_story_gate'] else 'failure'} on story loss alone.","",
           f"The first 536,870,912-target fit took {scratch['seconds']/60:.2f} minutes. The corpus contained 2,717,494 distinct synthetic English stories. The deployed fit used {end['targets']:,} targets in its last training stage. Each extra stage starts from the first scratch checkpoint. On one CPU thread Micro decoded {cpu['micro']['warm_tokens_per_second']:.1f} tokens/s and the reference {cpu['reference']['warm_tokens_per_second']:.1f} tokens/s for the same fixed-work benchmark.","",
           f"An exact substring audit found {audit['fully_covered']}/{s['n_stories']} complete test token sequences in the full training stream. In {audit['subsets']['less_than_half']['n']} cases the longest matching span covered less than half the test story. Synthetic test text can still share topics, constructions and shorter passages with training.","",
           "## Bilingual dialogue","","MiniMind-3 is a separate compression control. It uses 8 distinct layers and low-rank factors, initialized from the public teacher and recovered with hard targets plus distillation. Only factors, normalization weights and the tokenizer are needed at inference.","",
           "| Language | Checkpoint | Bits/byte ↓ | Loss difference from teacher [95% CI] | Both exact answers |","|---|---|---:|---|---:|"]
    for lang in ("zh","en"):
        for k in ("teacher","initial","final"):
            z=d["models"][k][lang];hh.append(f"| {lang} | {k} | {z['bpb']:.4f} | {ci(z['likelihood'])} | {z['exact_pairs']}/32 |")
    hh+=["",f"Compression changes {old:,} learned scalars to {n:,} ({old/n:.2f}×). The recovered model's three-part gate {'passed' if d['models']['final']['zh']['pass_gate'] else 'failed'} in Chinese and {'passed' if d['models']['final']['en']['pass_gate'] else 'failed'} in English. Each language has 64 held publisher answers and 32 paired authored questions. The four prompt constructions underrepresent ordinary conversation. Public data may have been seen by the teacher.","",
         "## External reading","","Belebele supplies 128 parallel passages and questions per language. Each of four answer rotations is scored from the model's first-letter distribution among A–D. A fixed letter yields exactly 25%. Free generation is also archived.","",
         "| Model | English rotation accuracy | Chinese rotation accuracy | English / Chinese cases correct on all four rotations |","|---|---:|---:|---:|"]
    for k in ("reference","micro","teacher","initial","final"):
        en,zh=[ext[k][l] for l in ("en","zh")];hh.append(f"| {k} | {en['rotated_accuracy']:.1%} | {zh['rotated_accuracy']:.1%} | {en['all_four']}/128 · {zh['all_four']}/128 |")
    hh+=["",f"Story models cropped {ext['micro']['en']['cropped']}/128 English and {ext['micro']['zh']['cropped']}/128 Chinese cases to their 256-token context. The MiniMind model family used complete prompts. The external test was supplementary and never used for selecting a checkpoint. [Belebele dataset and paper](https://huggingface.co/datasets/facebook/belebele)","",
         "## Reproduce","","Install the dependencies in `research/story-requirements.txt`. Run the CPU CLI in the repository root.","",
         '```sh','python -m radial.story_runtime "The fox opened the box." --model docs/micro/model',
         'python -m radial.factored_minimind "请用一句话描述秋天。" --model models/minimind-factored','```',"",
         "[Story registration](../research/tenfold/protocol.md) · [Dialogue registration](../research/tenfold/minimind-protocol.md) · [External reading registration](../research/tenfold/belebele-protocol.md) · [All checkpoint hashes](../evidence/tenfold/downloads.json) · [Training data and restrictions](../evidence/tenfold-dialogue/data.json) · [Original MiniMind](https://github.com/jingyaogong/minimind)","",
         "Cross-layer weight sharing, factorized embeddings, adaptive output layers and teacher distillation have published precedents. The evidence here is a controlled single-GPU test at two fixed parameter budgets. Model quality outside the measured domains and acceptance by a publication venue remain open.",""]
    from research.tenfold.ledger_report import section
    hh.extend(section())
    Path("references/tenfold.md").write_text("\n".join(hh))
    zh=["# 总参数降到十分之一以后","","[试用 103 万参数续写模型](https://lachlan.lazying.art/EquiSymbol/?model=micro) · [完整实验报告](../paper/tenfold.pdf) · [逐模型数据](tenfold.md)","",
        f"自研模型从 {full:,} 减到 {p:,} 个参数，缩小 {full/p:.2f} 倍；两个独立的注意力块交替执行六次。压缩 MiniMind 的对照实验从 {old:,} 减到 {n:,} 个参数，缩小 {old/n:.2f} 倍。两个小模型推理时都只加载自己的权重。","",
        "| 测试 | 原模型 | 压缩后 |","|---|---:|---:|",
        f"| 512 篇英文故事，bits/byte ↓ | {ref['stories']['bits_per_byte']:.4f} | {sw['stories']['bits_per_byte']:.4f} |",
        f"| 英文事实题，两问都自由答对 | {ref['facts']['all']['greedy']['both']}/48 | {sw['facts']['all']['greedy']['both']}/48 |",
        f"| 64 段 MiniMind 中文对话，bits/byte ↓ | {d['models']['teacher']['zh']['bpb']:.4f} | {d['models']['final']['zh']['bpb']:.4f} |",
        f"| 64 段 MiniMind 英文对话，bits/byte ↓ | {d['models']['teacher']['en']['bpb']:.4f} | {d['models']['final']['en']['bpb']:.4f} |","",
        f"自研续写模型的第一个随机种子在一张 RTX 4090 D 上训练了 {scratch['seconds']/60:.2f} 分钟，预测了 536,870,912 个词元。部署版按开发集选定。留出故事相对原模型多用的 bits/byte 为 {ci(sw['stories'])}，方括号是按整篇重采样的 95% 区间。预设上限为 +0.010。原模型和学生均在 8192 个符号上产生归一化概率。","",
        f"在每种语言各 32 组的成对问答中，MiniMind 原模型的中文、英文两问均完整答对的组数分别为 {d['models']['teacher']['zh']['exact_pairs']}、{d['models']['teacher']['en']['exact_pairs']}；压缩模型为 {d['models']['final']['zh']['exact_pairs']}、{d['models']['final']['en']['exact_pairs']}。完整回答与前缀匹配的计数见论文双语对照表。","",
        f"独立 Belebele 阅读题在 128 篇平行文章上轮换选项。压缩 MiniMind 英文、中文选择准确率为 {ext['final']['en']['rotated_accuracy']:.1%} 和 {ext['final']['zh']['rotated_accuracy']:.1%}；原模型分别为 {ext['teacher']['en']['rotated_accuracy']:.1%} 和 {ext['teacher']['zh']['rotated_accuracy']:.1%}。固定偏爱一个字母会得到 25%。","",
        "报告保留三次从零训练、传统 softmax、额外训练、蒸馏、双语外部阅读，以及原始回答、参数和时间。英文故事只覆盖一个合成语域。中英文实验只使用一个公开教师和一次恢复训练。",""]
    dialogue_rows=read(dp+"measurements.json")
    zh.extend(["## 固定开题的原始输出",""])
    for arm,label in [("teacher","原 MiniMind"),("final","614 万参数压缩版")]:
        example=dialogue_rows[arm]["samples"][0]
        if arm=="teacher":zh.extend([f"问题：{example['prompt']}",""])
        # Keep model-generated Markdown or HTML unexecutable in the report.
        from html import escape
        zh.extend([f"**{label}**（停止标志：{example['stop']}）","",
                   "<pre>"+escape(example["text"])+"</pre>",""])
    zh.insert(5,f"仅计算注意力和前馈块，原模型存储 {parts['reference']['blocks']:,} 个独立参数，新主干存储 {parts['student']['blocks']:,} 个。新主干每次预测仍执行六个块。这个区别也体现在实测的 CPU 速度和权重文件大小中。")
    zh.insert(6,"")
    zh.extend(section(chinese=True))
    Path("references/tenfold.zh.md").write_text("\n".join(zh))
    card=["# MiniMind-3 factored dialogue control","",f"An independently runnable {n:,}-parameter student of the {old:,}-parameter MiniMind-3 full-SFT model. Its output geometry is the original MiniMind vocabulary. The EquiSymbol story backbone is evaluated separately.","",
          "Run from the repository root with `python -m radial.factored_minimind \"What color is the sky?\"`. The tokenizer, tied factors and normalization weights are included here. The upstream data card lists Apache-2.0 and CC BY-NC 2.0 for the recovery corpus. See [source attribution](NOTICE.txt). Greedy generation uses the most recent 256 prompt tokens. Release SHA-256 digests in `release.json` are verified on every restore.","",
          f"Chinese / English held assistant loss after compression: {d['models']['final']['zh']['bpb']:.4f} / {d['models']['final']['en']['bpb']:.4f} bits per UTF-8 byte. The original teacher scored {d['models']['teacher']['zh']['bpb']:.4f} / {d['models']['teacher']['en']['bpb']:.4f}. This is an experimental compression checkpoint. [Full quality and timing results](../../references/tenfold.md) · [Upstream model and authors](https://github.com/jingyaogong/minimind) · [Apache 2.0 upstream license](LICENSE.upstream)",""]
    Path("models/minimind-factored/README.md").write_text("\n".join(card))


if __name__=="__main__":
    main()
