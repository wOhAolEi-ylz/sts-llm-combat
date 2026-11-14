// Builds the experiment plan / progress report in English and Chinese from one content
// definition, so both versions always say the same thing.
//   npm install docx@9.5.1   (once, in docs/ or anywhere on NODE_PATH)
//   node docs/build_docs.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, Footer, AlignmentType,
  LevelFormat, HeadingLevel, WidthType, ShadingType, BorderStyle, PageNumber,
} = require("docx");

const OUT = __dirname;
const CONTENT_WIDTH = 9360; // US Letter minus 1" margins, in DXA

// ---------------------------------------------------------------- content ----------------
// Each block: {h1|h2|p|bullets|numbers|table|code|note}. Strings come in pairs via t(en, zh).
function content(t) {
  return [
    { title: t("Slay the Spire LLM Agent", "杀戮尖塔 LLM 智能体") },
    { subtitle: t("Experiment plan and progress report", "实验大纲与当前进度") },
    { meta: t("Status as of November 14, 2026  ·  Repository: sts-rl (local git, initial commit c182ed8, not yet published)",
              "截至 2026 年 11 月 14 日  ·  代码仓库：sts-rl（本地 git，初始提交 c182ed8，尚未公开）") },

    { h1: t("1. Summary", "1. 概述") },
    { p: t("We are building a deep-learning project in which a locally hosted large language model (Qwen family, size still to be decided) learns to play the **combat** part of Slay the Spire. The model is first fine-tuned with LoRA to imitate a strong search-based bot (supervised fine-tuning, **SFT**), then improved with reinforcement learning (**GRPO**).",
           "这是一个深度学习项目：让一个本地部署的大语言模型（Qwen 系列，尺寸待定）学会打杀戮尖塔的**战斗**部分。先用 LoRA 微调，让模型模仿一个基于搜索的强 bot（监督微调，**SFT**），再用强化学习（**GRPO**）继续提升。") },
    { p: t("A small custom game mod lets us restart any fight from exactly the same state, so every fight can be played several times and the attempts compared with each other. This is what makes reinforcement learning practical in this game.",
           "我们写了一个小型游戏 mod，能让任意一场战斗从完全相同的状态重新开始。这样每场战斗都能打多次，把几次尝试互相比较——这正是在这个游戏里做强化学习可行的关键。") },
    { p: t("**Status:** the complete data pipeline is built and verified in the real game, and large-scale teacher data collection started on November 14, 2026. Next are the training code, the evaluation harness and the GPU environment.",
           "**进度：**完整的数据管线已经搭好，并在真实游戏里验证通过；大规模老师数据采集已于 2026 年 11 月 14 日开始。接下来是训练代码、评估模块和 GPU 环境。") },

    { h1: t("2. Goals and scope", "2. 目标与范围") },
    { bullets: [
      t("**Primary track:** the LLM makes every combat decision: which card to play on which enemy, which potion to drink, and when to end the turn.",
        "**主线：**LLM 做所有战斗决策——出哪张牌、打哪个敌人、喝哪瓶药水、什么时候结束回合。"),
      t("**Everything else** (map, shops, events, card-selection screens) is played by bottled_ai, an open-source rule-based bot (MIT licence). It also serves as the **teacher** that labels every decision.",
        "**其余部分**（地图、商店、事件、选牌界面）由开源规则 bot bottled_ai（MIT 协议）负责。它同时是给每个决策打标签的**老师**。"),
      t("**Secondary track** (already wired up): the LLM chooses post-combat card rewards.",
        "**副线**（已接好）：LLM 负责战斗后的选牌奖励。"),
      t("Character: Ironclad, Ascension 0.", "角色：铁甲战士，进阶 0。"),
      t("Not a goal: beating the strongest existing bots. The emphasis is on the deep-learning method and on clean, well-controlled experiments.",
        "不追求的目标：打败现有最强的 bot。重点是深度学习方法本身，以及干净、可控的实验。"),
    ] },

    { h1: t("3. Key design decisions", "3. 关键设计决策") },
    { table: {
      widths: [2700, 6660],
      head: [t("Decision", "决策"), t("Reason", "理由")],
      rows: [
        [t("RL on single fights, not whole runs", "按单场战斗做 RL，而不是整局"),
         t("A whole run has hundreds of decisions, one win/loss signal and heavy randomness, and takes about 10 minutes. A fight is a short episode with a dense reward (HP lost).",
           "一整局有几百个决策，却只有一个胜负信号，随机性又很强，还要打 10 分钟左右。一场战斗是很短的 episode，奖励（掉血）密集。")],
        [t("Same-start rollout groups (GRPO)", "同起点分组采样（GRPO）"),
         t("Reloading a fight's start save gives the same hand, draw order and enemy moves (verified). Differences between attempts therefore come from the policy alone, which keeps the advantage estimates low-variance.",
           "读取战斗开始时的存档，手牌、抽牌顺序、敌人行动都完全一样（已验证）。所以几次尝试之间的差别只来自策略本身，优势估计的方差很小。")],
        [t("bottled_ai as teacher", "用 bottled_ai 当老师"),
         t("It searches all card orders each turn and scores the results with about 40 hand-tuned terms. Its authors report 20% (Ironclad) to 52% (Watcher) win rates. It gives a label at every decision for free.",
           "它每回合搜索所有出牌顺序，用大约 40 项手调指标给结果打分；作者公布的胜率从 20%（铁甲战士）到 52%（观者）不等。每个决策都能免费拿到标签。")],
        [t("Text state + numbered actions; answer is one number", "文字状态 + 编号动作，回答一个编号"),
         t("Completions are one or two tokens and trivial to parse. One function renders the prompt both at play time and at training time, so the two never drift apart.",
           "输出只有一两个 token，解析非常简单。线上对局和离线训练用同一个函数生成提示词，两者不会出现偏差。")],
        [t("LoRA on a dense ~4–8B model", "在 4–8B 左右的 dense 模型上做 LoRA"),
         t("Fits the compute budget. RL updates carry little information per episode, so LoRA capacity is not the bottleneck.",
           "符合算力预算。RL 每个 episode 带来的信息量很少，LoRA 的容量不会成为瓶颈。")],
      ] } },

    { h1: t("4. System architecture", "4. 系统架构") },
    { code: [
      "Slay the Spire + ModTheSpire + BaseMod + Communication Mod + RLHooks (game side)",
      "        |  JSON state  /  command   (stdin / stdout)",
      "agent (Python): bottled_ai + combat & card-reward policy handlers",
      "        |-- policy: teacher | random | eps-teacher | end-turn | LLM (OpenAI-compatible API, e.g. vLLM)",
      "        |-- fight tracker, fight bank, same-start group controller (uses 'reload')",
      "        v",
      "JSONL logs --> build_sft.py / build_groups.py --> trainer (SFT, GRPO) --> LoRA adapter --> LLM server",
    ] },
    { table: {
      widths: [2700, 6660],
      head: [t("Component", "组件"), t("Role", "作用")],
      rows: [
        [t("Communication Mod (Workshop)", "Communication Mod（创意工坊）"),
         t("Lets an external program read the game state as JSON and send commands.", "让外部程序以 JSON 读取游戏状态并发送命令。")],
        [t("RLHooks (our mod, ~100 lines of Java)", "RLHooks（我们的 mod，约 100 行 Java）"),
         t("Adds a 'reload' command that rebuilds the current room from the save written when the room was entered.", "新增 reload 命令：用进入房间时写下的存档重建当前房间。")],
        [t("agent/ (Python)", "agent/（Python）"),
         t("Runs bottled_ai, hands combat and card-reward decisions to a policy, and logs every decision with the teacher's label.", "运行 bottled_ai，把战斗和选牌决策交给策略，并记录每个决策及老师标签。")],
        [t("Fight tracker and fight bank", "战斗记录与战斗存档库"),
         t("Records each fight's outcome and reward, and copies its start save into a bank for later replay and evaluation.", "记录每场战斗的结果和奖励，并把开局存档复制进存档库，用于之后回放和评估。")],
        [t("Group controller", "分组控制器"),
         t("Plays each fight G times from the same start, then lets the teacher play it once more so the run continues.", "每场战斗从同一起点打 G 次，再让老师打一次，使这一局能继续下去。")],
        [t("build_sft.py / build_groups.py", "build_sft.py / build_groups.py"),
         t("Turn logs into SFT chat data and into GRPO rows with group-normalised advantages.", "把日志转成 SFT 对话数据，以及带组内归一化优势的 GRPO 数据行。")],
        [t("scripts/launch_instances.ps1, scripts/collect.py", "scripts/launch_instances.ps1、scripts/collect.py"),
         t("Run several game instances side by side; collect data unattended with a watchdog that restarts stalled instances.", "并行运行多个游戏实例；无人值守采集数据，看门狗会重启卡住的实例。")],
      ] } },

    { h1: t("5. Data and model input", "5. 数据与模型输入") },
    { h2: t("5.1 What is logged", "5.1 记录的内容") },
    { bullets: [
      t("**combat_decision:** compact combat state, the list of legal actions (each with its game command), the teacher's choice, the policy's choice, fight id and attempt number.",
        "**combat_decision：**精简后的战斗状态、合法动作列表（每个动作附带游戏命令）、老师的选择、策略的选择、战斗编号和第几次尝试。"),
      t("**fight_end:** HP before and after, potions used, number of turns, outcome (win, death, timeout) and reward.",
        "**fight_end：**战前和战后的血量、用掉的药水数、回合数、结果（胜、死亡、超时）以及奖励。"),
      t("**decision / run_end:** card-reward decisions and the outcome of each run.", "**decision / run_end：**选牌决策，以及每一局的结果。"),
      t("Hidden information is respected: the draw pile is stored and shown as sorted counts, never in its real order.",
        "不泄露隐藏信息：抽牌堆只以排序后的计数存储和展示，从不暴露真实顺序。"),
    ] },
    { h2: t("5.2 What the model sees", "5.2 模型看到的输入") },
    { p: t("Each logged decision is rendered into two chat messages: a system message (role and objective) and a user message (the state as text plus a numbered list of legal actions). The target is the action number. A real example from the test data:",
           "每条决策记录会被渲染成两条对话消息：system 消息（角色与目标）和 user 消息（文字化的状态，加上编号的合法动作列表）。训练目标就是动作编号。下面是测试数据里的一个真实例子（模型输入为英文）：") },
    { code: [
      "Act 1, floor 1, turn 1. Normal fight.",
      "You: HP 80/80, block 5, energy 2. Powers: none.",
      "Relics: Burning Blood, Neow's Lament",
      "Potions: none",
      "Enemies (incoming attack damage this turn: 11):",
      "  [0] Jaw Worm: HP 1/40, block 0, intent attack 11. Powers: none.",
      "Hand (4): Strike (Attack, cost 1); Defend (Skill, cost 1); Defend (Skill, cost 1); Strike (Attack, cost 1)",
      "Draw pile (5): Bash, Defend, Strike x3",
      "Discard pile (1): Defend",
      "Exhausted (0): none",
      "",
      "Actions:",
      "1. Play Strike -> Jaw Worm [0]",
      "2. Play Defend",
      "3. End turn",
      "",
      "Reply with only the action number.",
    ] },
    { bullets: [
      t("Prompts are about 250–600 tokens. Test states had 6.4 legal actions on average (13 at most); duplicate actions are merged.",
        "提示词约 250–600 个 token。测试状态里平均有 6.4 个合法动作（最多 13 个）；重复的动作会合并。"),
      t("SFT rows: {\"messages\": [system, user, assistant]}. GRPO rows: {\"messages\": [system, user], \"completion\": \"1\", \"advantage\": A, \"reward\": r}.",
        "SFT 数据行：{\"messages\": [system, user, assistant]}。GRPO 数据行：{\"messages\": [system, user], \"completion\": \"1\", \"advantage\": A, \"reward\": r}。"),
    ] },
    { h2: t("5.3 Reward and advantage", "5.3 奖励与优势") },
    { bullets: [
      t("Fight reward r = (HP after − HP before) / max HP − 0.05 × potions used. A death scores −1.5. Timeouts and escapes are left out.",
        "战斗奖励 r = (战后血量 − 战前血量) / 最大血量 − 0.05 × 用掉的药水数。死亡记 −1.5。超时和逃跑不计入训练。"),
      t("Advantage of each attempt: A = (r − group mean) / (group std + ε). It is applied to every decision of that attempt; groups with identical rewards are dropped.",
        "每次尝试的优势：A = (r − 组内均值) / (组内标准差 + ε)，作用于这次尝试里的所有决策；奖励全部相同的组会被丢弃。"),
      t("Smoke Bomb is not offered to the policy: fleeing loses no HP and would be learned as \"always flee\".",
        "不向策略提供烟雾弹：逃跑不掉血，否则模型会学成\"每场都逃\"。"),
    ] },

    { h1: t("6. Experiment plan", "6. 实验计划") },
    { table: {
      widths: [1500, 3900, 2160, 1800],
      head: [t("Phase", "阶段"), t("Content", "内容"), t("Output", "产出"), t("Status", "状态")],
      rows: [
        [t("P0 Infrastructure", "P0 基础设施"), t("Game control, reload mod, agent, logging, data builders, parallel instances", "游戏控制、读档 mod、agent、日志、数据转换、多实例并行"), t("Verified pipeline", "验证通过的管线"), t("Done", "已完成")],
        [t("P1 Teacher data", "P1 老师数据"), t("Teacher plays everything on 2+ instances; fight bank recorded", "多个实例上全部由老师打；同时记录战斗存档库"), t("SFT dataset, fight bank", "SFT 数据集、战斗存档库"), t("In progress", "进行中")],
        [t("P2 SFT", "P2 SFT"), t("LoRA SFT; loss on the answer tokens only", "LoRA 微调，loss 只算答案部分"), t("SFT adapter; agreement with teacher", "SFT adapter；与老师的一致率"), t("Not started", "未开始")],
        [t("P3 Evaluation", "P3 评估"), t("Replay a fixed held-out set of banked fights for every policy; full runs on fixed seeds", "用固定的留出战斗存档对每个策略逐场回放评估；固定种子跑完整局"), t("Benchmark numbers", "基准结果"), t("Not started", "未开始")],
        [t("P4 GRPO", "P4 GRPO"), t("Iterate: roll out groups (G ≈ 8) with the current adapter → build_groups → policy-gradient update with KL to the SFT model → redeploy", "循环：用当前 adapter 采样分组（G ≈ 8）→ build_groups → 带 SFT 模型 KL 约束的策略梯度更新 → 重新部署"), t("RL adapter, training curves", "RL adapter、训练曲线"), t("Not started", "未开始")],
        [t("P5 Report", "P5 报告"), t("Baselines, ablations, figures, write-up", "基线、消融、图表、撰写报告"), t("Tables and figures", "表格和图"), t("Not started", "未开始")],
      ] } },
    { h2: t("6.1 Metrics", "6.1 指标") },
    { bullets: [
      t("Decision level: agreement with the teacher on held-out data, by action type.", "决策级：留出数据上与老师的一致率，按动作类型细分。"),
      t("Fight level (main metric): mean HP lost per fight and fight win rate on the held-out fight bank.", "战斗级（主指标）：在留出的战斗存档上每场平均掉血、战斗胜率。"),
      t("Run level: average floor reached and win rate on fixed seeds.", "整局级：固定种子下平均到达楼层和胜率。"),
      t("Training: mean reward, KL to the SFT model, policy entropy.", "训练过程：平均奖励、相对 SFT 模型的 KL、策略熵。"),
    ] },
    { h2: t("6.2 Baselines and ablations", "6.2 基线与消融") },
    { bullets: [
      t("Baselines: random, end-turn-only, bottled_ai teacher, zero-shot Qwen, SFT, SFT + GRPO.", "基线：随机、只结束回合、bottled_ai 老师、零样本 Qwen、SFT、SFT + GRPO。"),
      t("Ablations: model size (about 4B vs 8B); group size G; potion cost and death penalty; card descriptions in the prompt or not; teacher-only states vs states visited by the student (DAgger).",
        "消融：模型尺寸（约 4B 对 8B）；组大小 G；药水代价和死亡惩罚；提示词里是否加卡牌描述；只用老师走到的状态 vs 加入学生走到的状态（DAgger）。"),
    ] },

    { h1: t("7. Compute plan", "7. 算力计划") },
    { bullets: [
      t("**Local laptop (RTX 5080, 16 GB):** game instances, data collection, evaluation and inference: a ~4B model in bf16, or ~8B quantized. No network latency per decision.",
        "**本地笔记本（RTX 5080，16GB）：**跑游戏实例、采集数据、评估和推理：约 4B 的模型可用 bf16，约 8B 需要量化。每个决策都没有网络延迟。"),
      t("**Rented GPU, only for training bursts** (SFT and each GRPO update). Rollouts leave a GPU mostly idle because the game is the bottleneck, so no large GPU should be rented while rolling out. US options compared: RunPod, Vast.ai, Lambda. Free academic options worth checking: Rice CRC (NOTS cluster) and NSF ACCESS allocations.",
        "**租用 GPU，只在训练时短时间使用**（SFT 和每轮 GRPO 更新）。采样阶段瓶颈在游戏，GPU 大部分时间空闲，不应在采样时租大卡。已比较的美国平台：RunPod、Vast.ai、Lambda；值得了解的免费学术资源：Rice CRC（NOTS 集群）和 NSF ACCESS 额度。"),
      t("**Model size: to be decided.** If the main model is 8B, local inference must be quantized, so GRPO samples from a slightly different model than the one it trains; a 4B model avoids this.",
        "**模型尺寸：待定。**如果主模型选 8B，本地推理必须量化，GRPO 采样用的模型会和被训练的模型略有差别；选 4B 可以避免这个问题。"),
      t("**Software:** conda environment COMP576 with PyTorch 2.11 (CUDA 12.8), transformers 5.23, peft 0.21, trl 1.18, datasets, accelerate, bitsandbytes. vLLM needs Linux or WSL2.",
        "**软件：**conda 环境 COMP576，已装 PyTorch 2.11（CUDA 12.8）、transformers 5.23、peft 0.21、trl 1.18、datasets、accelerate、bitsandbytes。vLLM 需要 Linux 或 WSL2。"),
    ] },

    { h1: t("8. Current progress", "8. 当前进度") },
    { h2: t("8.1 Done and verified in the real game", "8.1 已完成并在真实游戏中验证") },
    { table: {
      widths: [2700, 6660],
      head: [t("Item", "项目"), t("Verification", "验证结果")],
      rows: [
        [t("Game control bridge", "游戏控制桥接"), t("Stable multi-run sessions with no parse errors.", "多局连续运行稳定，无解析错误。")],
        [t("Teacher integration", "老师接入"), t("bottled_ai reached floor 37 in about 8.5 minutes (game Fast Mode on).", "bottled_ai 约 8.5 分钟打到第 37 层（开启游戏快速模式）。")],
        [t("Card-reward pipeline", "选牌管线"), t("All 21 decisions of a smoke-test run logged with teacher labels.", "冒烟测试的 21 次选牌决策全部带老师标签记录。")],
        [t("RLHooks 'reload'", "RLHooks 读档"), t("About 1.5 s per reload. Hand, draw order and monsters identical across repeated reloads. Restoring a copied save replays an earlier fight exactly. Reload from the death screen works.",
                                                     "每次读档约 1.5 秒。多次读档后手牌、抽牌顺序、敌人完全一致。把复制的存档恢复回去，可以精确重现更早的一场战斗。死亡画面上读档也可用。")],
        [t("Parallel instances", "多实例并行"), t("Two instances ran simultaneously with independent saves.", "两个实例同时运行，存档互不干扰。")],
        [t("Combat pipeline", "战斗管线"), t("137 + 279 combat decisions logged, 100% teacher-labeled. Groups give different outcomes (the same slime fight ended at 87, 62 and 68 HP).",
                                             "记录了 137 + 279 条战斗决策，100% 带老师标签。分组结果有差异（同一场史莱姆战三次分别剩 87、62、68 血）。")],
        [t("Data builders", "数据转换"), t("279 SFT examples and 81 GRPO rows produced from test data.", "从测试数据生成了 279 条 SFT 样本和 81 条 GRPO 数据行。")],
        [t("Offline tests", "离线测试"), t("Action enumeration, teacher-label mapping, LLM path (stub server), reward, group advantages.", "动作枚举、老师标签映射、LLM 调用（模拟服务器）、奖励、组内优势。")],
        [t("Repository", "代码仓库"), t("Local git with initial commit; data, logs and bottled_ai are not tracked.", "本地 git，已有初始提交；数据、日志和 bottled_ai 不进版本库。")],
      ] } },
    { h2: t("8.2 In progress", "8.2 进行中") },
    { p: t("Teacher data collection on two instances since November 14, 2026 (the teacher plays everything; combat decisions, card rewards and the fight bank are recorded). A watchdog restarts any instance that stalls, and writes progress to data/collect.log.",
           "自 2026 年 11 月 14 日起，在两个实例上采集老师数据（全部由老师打，记录战斗决策、选牌和战斗存档库）。看门狗会重启卡住的实例，并把进度写入 data/collect.log。") },
    { h2: t("8.3 Not started", "8.3 未开始") },
    { bullets: [
      t("GPU training environment and vLLM inference server.", "GPU 训练环境和 vLLM 推理服务。"),
      t("SFT training script.", "SFT 训练脚本。"),
      t("Evaluation harness: a mode that replays the held-out fight bank fight by fight.", "评估模块：按留出的战斗存档逐场回放的评估模式。"),
      t("GRPO trainer and the rollout–train–deploy loop; recording rollout log-probabilities.", "GRPO 训练器和\"采样–训练–部署\"循环；记录采样时的 log-prob。"),
      t("Experiment tracking (TensorBoard or W&B) and result plots.", "实验记录（TensorBoard 或 W&B）和结果图表。"),
      t("Portable setup for publishing on GitHub (no machine-specific paths, first-run setup script, prebuilt mod).", "公开到 GitHub 所需的可移植配置（去掉本机路径、首次安装脚本、预编译 mod）。"),
    ] },

    { h1: t("9. Key numbers", "9. 关键数据") },
    { table: {
      widths: [5160, 4200],
      head: [t("Measurement", "测量项"), t("Value", "数值")],
      rows: [
        [t("Reload time", "读档耗时"), t("1.5–1.7 s", "1.5–1.7 秒")],
        [t("Teacher full run (Fast Mode)", "老师打一局（快速模式）"), t("Floor 37 in about 8.5 min", "约 8.5 分钟到第 37 层")],
        [t("One group: 3 attempts + continuation, normal fight", "一组：3 次尝试 + 接续，普通战斗"), t("About 1.5 min", "约 1.5 分钟")],
        [t("Legal actions per decision (test states)", "每个决策的合法动作数（测试状态）"), t("6.4 on average, 13 at most", "平均 6.4，最多 13")],
        [t("Prompt length", "提示词长度"), t("About 250–600 tokens", "约 250–600 token")],
        [t("Teacher computation per decision", "老师每次决策的计算时间"), t("About 4 ms", "约 4 毫秒")],
      ] } },

    { h1: t("10. Risks and known issues", "10. 风险与已知问题") },
    { bullets: [
      t("**Card effects are not in the prompt** (Communication Mod reports names only), so the model must learn them. Adding card descriptions is planned as an ablation.",
        "**提示词里没有卡牌效果**（Communication Mod 只给卡名），模型得自己学会。计划把加入卡牌描述作为一项消融。"),
      t("**SFT gap:** an imitating student is usually weaker than its teacher and errors compound within a fight. GRPO is meant to close this gap.",
        "**SFT 差距：**模仿出来的学生通常不如老师，一场战斗里的错误还会累积。GRPO 就是用来缩小这个差距的。"),
      t("**Long boss fights** make credit assignment harder; training starts with normal and elite fights.", "**boss 战很长**，信用分配更难；训练先从普通战斗和精英战开始。"),
      t("**Throughput:** the game, not the GPU, limits the number of rollouts; more instances and CPU help.", "**吞吐量：**限制采样数量的是游戏而不是 GPU；多开实例、加 CPU 有帮助。"),
      t("**Quantization mismatch** if an 8B model must be quantized for local inference.", "**量化不一致：**如果 8B 模型本地推理必须量化，会出现这个问题。"),
      t("**Engine quirks handled in code:** the first combat state may show enemy intent \"DEBUG\" (the agent looks again); bottled_ai returns no command on some screens such as Elixir's card selection (we fall back to default handlers); bottled_ai's internal memory is not updated when the student deviates (minor label noise).",
        "**已在代码中处理的引擎问题：**战斗第一个状态里敌人意图可能显示 \"DEBUG\"（agent 会再看一次）；bottled_ai 在灵药选牌等界面不返回命令（改由默认 handler 兜底）；学生偏离老师时 bottled_ai 的内部记忆不会更新（带来少量标签噪声）。"),
    ] },

    { h1: t("11. Next steps and open decisions", "11. 下一步与待定事项") },
    { numbers: [
      t("Keep collecting teacher data; split the fight bank into training and evaluation sets by run.", "继续采集老师数据；按局把战斗存档库分成训练集和评估集。"),
      t("Implement the fight-bank evaluation mode and log-probability recording (no GPU needed).", "实现战斗存档库评估模式，并记录 log-prob（不需要 GPU）。"),
      t("Set up the training environment and vLLM, and run the whole loop end to end with a small model.", "搭好训练环境和 vLLM，用小模型把整个流程从头到尾跑通。"),
      t("Choose the model size and GPU platform; train the SFT adapter and evaluate it.", "确定模型尺寸和 GPU 平台；训练 SFT adapter 并评估。"),
      t("Run iterative GRPO, then the baselines and ablations, and write up the results.", "进行迭代 GRPO，然后跑基线和消融，撰写结果。"),
    ] },
    { p: t("**Open decisions:** model size, GPU platform, group size G, and the reward constants (potion cost, death penalty).",
           "**待定事项：**模型尺寸、GPU 平台、组大小 G，以及奖励常数（药水代价、死亡惩罚）。") },

    { h1: t("12. Repository and how to run", "12. 代码仓库与运行方式") },
    { table: {
      widths: [2700, 6660],
      head: [t("Path", "路径"), t("Contents", "内容")],
      rows: [
        [t("agent/", "agent/"), t("Agent, policies, combat and card-reward handlers, data builders, offline tests.", "agent、策略、战斗和选牌 handler、数据转换、离线测试。")],
        [t("rlhooks/", "rlhooks/"), t("Source of the reload mod and its in-game test; build.sh installs the jar into the game's mods/ folder.", "读档 mod 源码和游戏内测试；build.sh 把 jar 安装到游戏的 mods/ 目录。")],
        [t("scripts/", "scripts/"), t("launch.ps1 (one game), launch_instances.ps1 (N instances), collect.py (unattended collection).", "launch.ps1（单个游戏）、launch_instances.ps1（N 个实例）、collect.py（无人值守采集）。")],
        [t("docs/", "docs/"), t("This report and the script that builds it.", "本报告及生成它的脚本。")],
        [t("bottled_ai/, data/, logs/", "bottled_ai/、data/、logs/"), t("Not tracked by git: the teacher bot (cloned separately) and collected data.", "不进 git：老师 bot（单独克隆）和采集到的数据。")],
      ] } },
    { p: t("Requirements: Slay the Spire on Steam with ModTheSpire, BaseMod and Communication Mod from the Workshop; Python 3.11+; the RLHooks jar in the game's mods/ folder; Communication Mod's command pointing at agent/run_agent.py. Useful commands:",
           "运行条件：Steam 上的杀戮尖塔，并从创意工坊订阅 ModTheSpire、BaseMod 和 Communication Mod；Python 3.11 以上；RLHooks 的 jar 放在游戏的 mods/ 目录；Communication Mod 的命令指向 agent/run_agent.py。常用命令：") },
    { code: [
      "python scripts/collect.py --instances 2      # unattended teacher data collection",
      "python scripts/collect.py --stop             # stop it",
      "python agent/test_combat_offline.py          # offline checks",
      "python agent/build_sft.py --task combat --out data/sft_combat",
      "python agent/build_groups.py --out data/groups.jsonl",
    ] },
  ];
}

// ---------------------------------------------------------------- rendering --------------
function build(lang) {
  const t = (en, zh) => (lang === "en" ? en : zh);
  const latin = "Calibri";
  const east = "Microsoft YaHei";
  const font = { ascii: latin, hAnsi: latin, cs: latin, eastAsia: east };
  const mono = { ascii: "Consolas", hAnsi: "Consolas", cs: "Consolas", eastAsia: east };
  const ACCENT = "1F3864";

  // **bold** markup inside strings
  const runs = (text, extra = {}) => text.split(/(\*\*[^*]+\*\*)/).filter(Boolean).map((s) =>
    s.startsWith("**") ? new TextRun({ text: s.slice(2, -2), bold: true, font, ...extra })
                       : new TextRun({ text: s, font, ...extra }));

  const numberingConfig = [{
    reference: "bullets",
    levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
               style: { paragraph: { indent: { left: 540, hanging: 270 } } } }],
  }];
  let numberedLists = 0;

  const cellBorder = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
  const borders = { top: cellBorder, bottom: cellBorder, left: cellBorder, right: cellBorder };

  const children = [];
  for (const b of content(t)) {
    if (b.title) {
      children.push(new Paragraph({ spacing: { before: 0, after: 60 }, children: [
        new TextRun({ text: b.title, bold: true, size: 44, color: ACCENT, font })] }));
    } else if (b.subtitle) {
      children.push(new Paragraph({ spacing: { after: 60 }, children: [
        new TextRun({ text: b.subtitle, size: 30, color: "404040", font })] }));
    } else if (b.meta) {
      children.push(new Paragraph({ spacing: { after: 240 },
        border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: ACCENT, space: 6 } },
        children: [new TextRun({ text: b.meta, size: 18, color: "595959", font })] }));
    } else if (b.h1) {
      children.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: b.h1, font })] }));
    } else if (b.h2) {
      children.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: b.h2, font })] }));
    } else if (b.p) {
      children.push(new Paragraph({ spacing: { after: 120 }, children: runs(b.p) }));
    } else if (b.bullets) {
      for (const item of b.bullets) {
        children.push(new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 },
                                      children: runs(item) }));
      }
    } else if (b.numbers) {
      const ref = "numbers" + (++numberedLists);
      numberingConfig.push({ reference: ref, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.",
        alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] });
      for (const item of b.numbers) {
        children.push(new Paragraph({ numbering: { reference: ref, level: 0 }, spacing: { after: 80 },
                                      children: runs(item) }));
      }
    } else if (b.code) {
      b.code.forEach((line, i) => children.push(new Paragraph({
        shading: { type: ShadingType.CLEAR, fill: "F2F2F2", color: "auto" },
        spacing: { before: i === 0 ? 120 : 0, after: i === b.code.length - 1 ? 160 : 0 },
        indent: { left: 120, right: 120 },
        children: [new TextRun({ text: line.length ? line : " ", font: mono, size: 17 })] })));
    } else if (b.table) {
      const { widths, head, rows } = b.table;
      const total = widths.reduce((a, c) => a + c, 0);
      if (total !== CONTENT_WIDTH) throw new Error("table widths sum to " + total);
      const cell = (text, w, header) => new TableCell({
        width: { size: w, type: WidthType.DXA }, borders,
        shading: header ? { type: ShadingType.CLEAR, fill: "D9E2F3", color: "auto" } : undefined,
        margins: { top: 60, bottom: 60, left: 100, right: 100 },
        children: [new Paragraph({ children: runs(text, header ? { bold: true, size: 19 } : { size: 19 }) })],
      });
      children.push(new Table({
        width: { size: CONTENT_WIDTH, type: WidthType.DXA }, columnWidths: widths,
        rows: [new TableRow({ tableHeader: true, children: head.map((h, i) => cell(h, widths[i], true)) })]
          .concat(rows.map((r) => new TableRow({ children: r.map((c, i) => cell(c, widths[i], false)) }))),
      }));
      children.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
    }
  }

  return new Document({
    creator: "sts-rl",
    title: t("Slay the Spire LLM Agent — Experiment plan and progress", "杀戮尖塔 LLM 智能体——实验大纲与当前进度"),
    styles: {
      default: {
        document: { run: { font, size: 21 }, paragraph: { spacing: { line: 276 } } },
        heading1: { run: { font, size: 30, bold: true, color: ACCENT },
                    paragraph: { spacing: { before: 320, after: 120 }, keepNext: true } },
        heading2: { run: { font, size: 24, bold: true, color: "2F5496" },
                    paragraph: { spacing: { before: 200, after: 80 }, keepNext: true } },
      },
    },
    numbering: { config: numberingConfig },
    sections: [{
      properties: { page: { size: { width: 12240, height: 15840 },
                            margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "808080", font })] })] }) },
      children,
    }],
  });
}

(async () => {
  for (const [lang, name] of [["en", "sts-rl_plan_and_progress_EN.docx"], ["zh", "sts-rl_plan_and_progress_ZH.docx"]]) {
    const buf = await Packer.toBuffer(build(lang));
    fs.writeFileSync(path.join(OUT, name), buf);
    console.log("wrote", path.join(OUT, name), buf.length, "bytes");
  }
})();
