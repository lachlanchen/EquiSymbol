# The shared research conversation

This turn-by-turn index follows the public conversation in its original order. Historical performance numbers belong to the original experiments. The current GPU release supplies separate measurements. [Original shared conversation](https://chatgpt.com/share/6b1a8cad-7c68-83ea-908f-23a8125ddf6c)

| Turn | Speaker | Subject |
|---:|---|---|
| 1 | User | Asks for a sigmoid-like function that can emit any integer smoothly. |
| 2 | Assistant | Develops smooth staircases, distinguishes a continuous surrogate from discrete sampling, and gives an intermediate-value obstruction. |
| 3 | User | Asks how to give large and small integers equal probability. |
| 4 | Assistant | Explains finite uniform distributions, the impossibility of a uniform probability on all integers, and alternatives based on tails and digit sequences. |
| 5 | User | Requests a concrete design. |
| 6 | Assistant | Proposes the Smooth Integer Generator with a length law and shared digit decisions. Discusses dependence among digits. |
| 7 | User | Requests an executable small Transformer or MiniMind test. |
| 8 | Assistant | The exported public answer body is empty. |
| 9 | User | Specifies equal transition distance between identities, illustrated by jumping from a center to any integer. |
| 10 | Assistant | Introduces a hub or simplex identity geometry, toy switching results and an MLP control. Separates abstract route length from learned hidden-vector distance. |
| 11 | User | Requests definitions, derivations, Lean proofs and experiments on practical problems. |
| 12 | Assistant | Extends the geometry to state routing, transition kernels, grouped language modeling, and open strings. Reports CPU experiments and records the original Lean verification limitation. |
| 13 | User | Requests a research-paper treatment with figures and tables. |
| 14 | User | Specifies LaTeX and a compiled PDF. |
| 15 | Assistant | Reports the first illustrated paper and source bundle. |
| 16 | User | Narrows the setting to finite symbols, requests revised proofs, parameter-efficient language modeling and comparisons on actual text. |
| 17 | Assistant | Describes finite identity spaces and the shared group/slot model. Reports budget-dependent CPU results, low-frequency failures and the cost of an independence approximation. |
| 18 | User | Asks how the minimum sufficient structure question connects to ILM. |
| 19 | Assistant | Discusses information carried by visual structure, symbol semantics and context. Proposes measuring resource and predictive trade-offs. |
| 20 | User | Requests a unified research article, including proofs and a model specification. |
| 21 | Assistant | Describes an earlier Radial-ILM architecture and its research manuscript. |
| 22 | User | Requests more complete mathematical and architectural development and evidence about improvements to language models. |
| 23 | Assistant | Reports Radial-ILM v3 with copy, sparse counts, likelihood checks, byte coverage corrections and controlled small-model studies. |
| 24 | User | Gives the company affiliation and requests a consolidated archive including code, proofs, papers and earlier versions. |
| 25 | Assistant | Reports consolidation of the research releases, updated affiliations and checksums. |
| 26 | User | Reports a download problem. |
| 27 | Assistant | Offers the full archive and six partial downloads. |
| 28 | User | Asks for stronger proofs, a better specified architecture and deeper empirical testing. |
| 29 | Assistant | Describes v4 predictive sufficiency, Bayesian routing, bounded online evidence, comparisons on transferred sources and reversible coding. Lists separate v4 source and checkpoint attachments. |
| 30 | User | Shares three lines of related research on recursive language models, representation learning and sampling-based fine-tuning. |
| 31 | Assistant | Relates those proposals to adaptive computation and predictive representations, and outlines a recursive predictive radial model as a research direction. |

### 从聊天提问到可检验的命题

| 原对话轮次 | 数学问题或实证问题 | 可复核的答案 |
|---|---|---|
| 1–6 | 平滑输出整数，能否让任意整数等概率出现 | 连通域上的连续整数值函数恒定；有限集合可严格均匀，无限可数集合可全支持。见证明集第 1 节。 |
| 7–12 | 如何让不同符号都能从中心等距到达 | 单纯形、星形度量、跳过当前符号的精确采样、重置链的收缩率见附录 S2。有限维欧氏空间最多容纳维数加一的等距点。 |
| 13–17 | 等距能否降低预测成本和参数量 | 附录 S3–S4 给出分组的信息代价及参数计数，第 2 节给出条件对数优势矩阵所需的最小秩。预测性能按实际训练与测试报告。 |
| 18–23 | 何为最小充分表示；视觉、复制和计数能增加什么 | 附录 S1、S3–S7 给出压缩损失、条件互信息、混合似然和剪枝界。命题逐一列有假设与证明。 |
| 24–27 | 署名、归档与下载 | 属于原始资料的交付记录。材料清单列出已核对的版本和校验值。 |
| 28–29 | 稀疏修正的最优解；是否能保证不损失语言能力 | 第 2 节给出单侧修正的凸优化证明及边界反例；文档混合的单比特界适用于累积对数损失。v4 附件中未显示的命题无法逐条核对。 |
| 30–31 | 递归、预测表征和采样课程一定提高语言能力吗 | 第 3 节分别给出反例。这三项是实证研究问题，未在本次训练中联合验证。 |

[完整证明集及原稿中的 34 个结果](../paper/radial-proofs.pdf) · [逐条 Lean 审计](../evidence/formal-audit.json) · [有限算例](../evidence/radial-geometry.json)
