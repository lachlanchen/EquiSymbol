"""Render the registered record-reading endpoint from the archived decisions."""
import json
from pathlib import Path


def read(name):
    return json.loads((Path("evidence/tenfold-ledger")/name).read_text())


def table_data():
    result=read("result.json")
    return [[level,task,str(data["counts"]["small"][task]),str(data["counts"]["large"][task])]
            for level,data in result["levels"].items() for task in ("color","location","recipient")]


def section(chinese=False):
    result=read("result.json")
    text=["## 英文记录问答" if chinese else "## Reading short English records",""]
    text.append("两种模型都看到相同的 8,192 批训练数据。我们把两件物品的颜色、位置或收件人互换，问题保持原样。只有两次都自由生成正确答案并输出结束符，才算答对一组。128 个测试家庭的人名与物品组合均未用于适配训练。每类问题在每种句式下各有 128 组。"
        if chinese else "Both checkpoints received the same 8,192 training batches. Swapping two values changes the answer to an otherwise identical question. A pair earns credit when the model freely generates the correct word and stops on both versions. Each task and layout has 128 pairs drawn from families of names and objects held out from adaptation.")
    text += ["","| 句式 | 任务 | 103 万参数 | 1054 万参数 |" if chinese else "| Wording | Task | 1.03M | 10.54M |","|---|---|---:|---:|"]
    for level,task,s,l in table_data():
        if chinese:
            level={"familiar":"熟悉句式","unseen":"新句式"}[level]
            task={"color":"颜色","location":"位置","recipient":"收件人"}[task]
        text.append(f"| {level} | {task} | {s}/128 | {l}/128 |")
    for level,v in result["levels"].items():
        small,large=[sum(v["counts"][name].values()) for name in ("small","large")]
        lo,hi=[100*x for x in v["ci"]]
        if chinese:
            label={"familiar":"熟悉句式","unseen":"新句式"}[level]
            text+=["",f"{label}中小模型答对 {small}/384，大模型答对 {large}/384。按家庭重采样，准确率差的 95% 区间为 [{lo:+.2f}, {hi:+.2f}] 个百分点。预设检验{'通过' if v['passed'] else '未通过'}。"]
        else:
            text+=["",f"For {level} wording the small and large readers scored {small}/384 and {large}/384. The family-paired 95% interval for the difference was [{lo:+.2f}, {hi:+.2f}] percentage points. The registered endpoint {'passed' if v['passed'] else 'failed'}."]
    story=result["fresh_story_bpb"]
    text+=["",(f"另外 256 篇未用于选择的故事上，小模型适配前后分别为 {story['small_before']:.4f} 和 {story['small_after']:.4f} bits/byte，大模型为 {story['large_before']:.4f} 和 {story['large_after']:.4f}。这项实验只检验人工构造的双物品英文记录。开放问答的两个模型此前均为 0/48，说明两者在该组题上都缺乏可靠表现。"
        if chinese else f"On a further 256 held stories the small model changed from {story['small_before']:.4f} to {story['small_after']:.4f} bits/byte after adaptation. The large model changed from {story['large_before']:.4f} to {story['large_after']:.4f}. This comparison covers deliberately constructed two-object records. Both original models scored zero on the earlier 48-pair free test, so matching those scores supplies no positive evidence of competence."),
        "", "[在线改写记录与问题](https://lachlan.lazying.art/EquiSymbol/records/) · [原始答案和测试设计](../evidence/tenfold-ledger/)" if chinese else
        "[Try the record reader](https://lachlan.lazying.art/EquiSymbol/records/) · [All pairs, outputs and model hashes](../evidence/tenfold-ledger/) · [Prospective protocol](../research/tenfold/ledger-protocol.md)",""]
    return text
