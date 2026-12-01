// Builds the experiment record in English (docs/EXPERIMENTS.md, tracked) and Chinese
// (docs/EXPERIMENTS_ZH.md, not tracked) from one content definition, so both versions always say
// the same thing. No dependencies:  node docs/build_docs.js
// Numbers come from data/eval/report_heldout.json, data/eval/report_full.json,
// data/eval/full_runs_per_seed.csv and models/<name>/ (see section 8).
const fs = require("fs");
const path = require("path");

// ---------------------------------------------------------------- content ----------------
// Each block: {title|meta|h1|h2|p|bullets|numbers|table|code}. Strings come in pairs via t(en, zh).
function content(t) {
  return [
    { title: t("Slay the Spire LLM Agent: Experiment Record", "杀戮尖塔 LLM 智能体：实验记录") },
    { meta: t("Status as of November 30, 2026. Repository: github.com/wOhAolEi-ylz/sts-llm-combat. All numbers below are reproducible from the files listed in section 8.",
              "截至 2026 年 11 月 30 日。代码仓库：github.com/wOhAolEi-ylz/sts-llm-combat。下文所有数字都能从第 8 节列出的文件复现。") },

    { h1: t("1. Summary", "1. 概述") },
    { p: t("A locally served language model (**Qwen3-14B** with a LoRA adapter) plays every combat decision of Slay the Spire: which card to play on which enemy, which potion to drink, and when to end the turn. Everything outside combat is played by the rule-based bot bottled_ai, which is also the **teacher** the model learns from (section 9 gives its source and licence).",
           "让一个本地部署的大语言模型（**Qwen3-14B** 加 LoRA adapter）负责杀戮尖塔里所有战斗决策：出哪张牌、打哪个敌人、喝哪瓶药水、什么时候结束回合。战斗以外的部分由规则 bot bottled_ai 来打，它同时也是模型模仿的**教师**（出处和许可证见第 9 节）。") },
    { p: t("We trained five models: plain imitation (SFT), fight-level GRPO, DAgger, single-decision branch GRPO, and SFT with each action's immediate effect written into the prompt. The final metric is the whole run: every policy plays the same 50 fixed seeds.",
           "一共训练了五个模型：纯模仿（SFT）、整场战斗级 GRPO、DAgger、单决策分支 GRPO，以及在提示词里写出每个动作即时效果的 SFT。最终指标是完整对局：所有策略打同样的 50 个固定种子。") },
    { bullets: [
      t("**Teacher:** 13 of 50 runs won (26%), mean floor 38.3.", "**教师：**50 局通关 13 局（26%），平均 38.3 层。"),
      t("**The five LLM models:** 4 to 6 wins (8–12%), mean floor 32.0–33.8. They do not differ from each other significantly; every one of them is clearly below the teacher (4.5–6.3 floors less on the same seeds).",
        "**五个 LLM 模型：**通关 4–6 局（8–12%），平均 32.0–33.8 层。它们彼此之间没有显著差别，但都明显不如教师（同种子少走 4.5–6.3 层）。"),
      t("**Per fight the gap is small:** on 240 held-out fights SFT loses only 0.018 reward per fight to the teacher and closes 97% of the gap between random play and the teacher. Over a whole run these small losses add up, mostly at the act bosses.",
        "**单场战斗看差距很小：**在 240 场留出战斗上，SFT 每场只比教师少 0.018 奖励，补上了随机策略到教师之间 97% 的差距。但一整局下来，这些小损失会累积，主要输在每一幕的 Boss 战。"),
      t("**Nothing beyond SFT improved play.** GRPO, DAgger and branch GRPO left the policy where it was or made it worse. Action effects in the prompt raised teacher agreement from 84.0% to 86.6% but not the results.",
        "**SFT 之后的方法都没有让模型打得更好。**GRPO、DAgger 和分支 GRPO 要么没改变策略，要么让它变差。提示词里加动作效果让和教师的一致率从 84.0% 升到 86.6%，但成绩没有提高。"),
      t("**Why:** the loss sits in a few decisions. When the student disagrees with the teacher, the choice usually costs nothing; the worst 10% of disagreements carry 86% of the loss, and they are mostly multi-step calculations in boss fights, where the teacher searches up to 11,000 play orders per decision.",
        "**原因：**损失集中在少数决策上。学生和教师选得不一样时，大多数情况其实不吃亏；最差的 10% 分歧占了 86% 的损失，主要是 Boss 战里需要多步计算的决策，而教师每个决策会搜索最多 11,000 种出牌顺序。"),
    ] },

    { h1: t("2. Setup", "2. 实验设置") },
    { h2: t("2.1 Game and task", "2.1 游戏与任务") },
    { bullets: [
      t("Ironclad, Ascension 0, English game text, Fast Mode. The game talks to the agent through Communication Mod (stdin/stdout).",
        "角色铁甲战士，进阶 0，游戏语言英文，开启快速模式。游戏通过 Communication Mod（标准输入输出）和 agent 通信。"),
      t("The model makes every combat decision. Map, card rewards, shops, events and card-selection screens are played by bottled_ai's REQUESTED_STRIKE strategy, the same as in the data-collection runs.",
        "模型负责全部战斗决策。地图、选牌奖励、商店、事件和选牌界面由 bottled_ai 的 REQUESTED_STRIKE 策略来打，和采集数据时一样。"),
      t("A small mod of our own (RLHooks, `rlhooks/`) adds a `reload` command that restarts the current fight from its autosave in about 1.5 s. This makes held-out fights and GRPO groups replayable from exactly the same start.",
        "我们自己写的小 mod（RLHooks，`rlhooks/`）加了一个 `reload` 命令，约 1.5 秒就能从存档把当前战斗重新开始。这样留出战斗和 GRPO 的组都能从完全相同的起点重放。"),
    ] },
    { h2: t("2.2 Teacher", "2.2 教师") },
    { p: t("The teacher is bottled_ai's combat search, used unmodified. At each decision it enumerates the orders in which the cards in hand can be played this turn (breadth-first, at most 11,000 paths), simulates each to the end of the turn, and ranks the end states with a fixed list of comparisons (lethal, incoming damage, HP, enemy HP, powers, and so on), with special rules for bosses and some elites. It plays the first card of the best path and then searches again. Given a state it is deterministic.",
           "教师就是 bottled_ai 的战斗搜索，没有做任何修改。每个决策时，它会枚举这一回合手牌所有可能的出牌顺序（广度优先，最多 11,000 条路径），把每条模拟到回合结束，再用一串固定的比较规则（能否斩杀、承受伤害、血量、敌人血量、能力等）给结局排序，Boss 和部分精英有专门的规则。它只打出最佳路径的第一张牌，然后重新搜索。给定状态时它的决策是确定的。") },
    { h2: t("2.3 Prompt", "2.3 提示词") },
    { p: t("The model sees the state as plain text (not JSON) and a numbered list of legal actions, and replies with the number only. Training and play build the prompt with the same code (`agent/combat_prompts.py`). Example (only the last model also gets the text after `|`; some lines are left out):",
           "模型看到的是纯文本形式的状态（不是 JSON）和一个带编号的合法动作列表，只回复动作编号。训练和对局用同一份代码生成提示词（`agent/combat_prompts.py`）。示例（只有最后一个模型会看到 `|` 后面的内容；省略了几行）：") },
    { code: [
      "Act 1, floor 1, turn 1. Normal fight.",
      "You: HP 80/80, block 0, energy 3. Powers: none.",
      "Relics: Burning Blood, Maw Bank",
      "Enemies (incoming attack damage this turn: 3):",
      "  [0] Acid Slime (S): HP 8/8, block 0, intent attack 3. Powers: none.",
      "  [1] Spike Slime (M): HP 30/30, block 0, intent debuff. Powers: none.",
      "Hand (5): Strike (Attack, cost 1); Strike (Attack, cost 1); Defend (Skill, cost 1); ...",
      "Draw pile (5): Defend x2, Strike x3",
      "",
      "Actions (after |: what it does right now):",
      "1. Play Strike -> Acid Slime (S) [0] | Acid Slime (S) [0] HP 8->2",
      "4. Play Bash -> Acid Slime (S) [0] | Acid Slime (S) [0] HP 8->0 (dies)",
      "6. End turn | you take 3 attack damage",
      "",
      "Reply with only the action number.",
    ] },
    { h2: t("2.4 Model and compute", "2.4 模型与算力") },
    { bullets: [
      t("Base model Qwen3-14B (bf16), thinking off, temperature 0 in evaluation. LoRA rank 16, alpha 32, dropout 0.05 on every linear layer; one adapter is 246 MB.",
        "基座模型 Qwen3-14B（bf16），关闭思考模式，评测时温度为 0。LoRA 秩 16、alpha 32、dropout 0.05，作用于所有线性层；每个 adapter 246 MB。"),
      t("Training and serving: one H100 SXM 80 GB rented on Vast.ai, vLLM with LoRA. The game runs on a laptop (RTX 5080 Laptop, 16 GB) with up to 12 instances, reaching vLLM through an SSH tunnel.",
        "训练和推理：在 Vast.ai 租的一张 H100 SXM 80 GB，用 vLLM 加载 LoRA。游戏在笔记本（RTX 5080 Laptop，16 GB）上跑，最多 12 个实例，通过 SSH 隧道访问 vLLM。"),
      t("Speed: median model request 0.54 s, mostly network. Per card within a turn the LLM takes 1.06 s against the teacher's 0.53 s (the game itself needs about 0.5 s).",
        "速度：模型请求中位数 0.54 秒，大部分是网络延迟。回合内每出一张牌，LLM 要 1.06 秒，教师 0.53 秒（游戏本身约 0.5 秒）。"),
    ] },
    { h2: t("2.5 Data", "2.5 数据") },
    { p: t("288 finished teacher runs (about 20% wins) gave 81,693 combat decisions and 5,004 fight-start saves. They are split by run: 74,688 training and 7,005 validation examples (261 / 27 runs). A prompt is 361 tokens on average.",
           "288 局完整的教师对局（胜率约 20%）产生了 81,693 个战斗决策和 5,004 个战斗开局存档。按局划分：74,688 个训练样本和 7,005 个验证样本（261 / 27 局）。提示词平均 361 个 token。") },
    { h2: t("2.6 Evaluation", "2.6 评测方法") },
    { numbers: [
      t("**Teacher agreement** on the 7,005 validation examples: an offline check during training.", "**和教师的一致率**：在 7,005 个验证样本上测，训练时的离线检查。"),
      t("**Held-out fights:** 240 saved fights from validation runs only (every elite and boss fight plus normal fights), each played once from the same start. Fight reward = HP change / max HP − 0.05 per potion drunk; a death scores −1.5. Policies are compared fight by fight (paired mean difference ± standard error).",
        "**留出战斗：**240 场只来自验证局的战斗存档（所有精英和 Boss 战，加上普通战斗），每场从同一起点打一次。战斗奖励 = 血量变化 / 最大血量 − 每瓶药水 0.05；死亡记 −1.5。策略之间逐场配对比较（配对平均差 ± 标准误）。"),
      t("**Full runs (final metric):** 50 fixed seeds never used in training or collection. Win rate with a 95% Wilson interval, mean floor ± standard error, floor difference paired by seed, and an exact sign test (McNemar) on the seeds only one of two policies won.",
        "**完整对局（最终指标）：**50 个从未在训练或采集中用过的固定种子。报告胜率（95% Wilson 区间）、平均层数 ± 标准误、同种子配对的层数差，以及对“只有一方通关”的种子做精确符号检验（McNemar）。"),
    ] },
    { p: t("Baselines on the held-out fights: teacher −0.273 (90.8% of fights survived), random actions −0.981 (45.4%), always end turn −1.484 (1.3%). Teacher replays reproduce the original end HP in 230 of 240 fights; most mismatches are boss fights with a random-card potion, so replays are nearly, not fully, deterministic.",
           "留出战斗上的基线：教师 −0.273（存活 90.8%），随机动作 −0.981（45.4%），永远结束回合 −1.484（1.3%）。教师重放时 240 场里有 230 场的结束血量和原始记录一致；不一致的多数是喝了随机卡牌药水的 Boss 战，所以重放几乎、但不完全是确定的。") },

    { h1: t("3. The five models", "3. 五个模型") },
    { p: t("Each model has its own folder in `models/` with its training arguments, training log and results. The adapter weights are not in git (246 MB each); they are attached to the GitHub release `models-2026-11-30`, one zip per model.",
           "每个模型在 `models/` 下都有单独的文件夹，里面有训练参数、训练日志和结果。adapter 权重不进 git（每个 246 MB），而是作为附件放在 GitHub Release `models-2026-11-30` 里，每个模型一个 zip。") },

    { h2: t("3.1 sft14b: supervised fine-tuning", "3.1 sft14b：监督微调") },
    { bullets: [
      t("**Training:** imitation of the teacher's choice on the 74,688 training examples, from the base model. lr 2e-4, batch 16, 2 epochs (9,336 steps), 3% warm-up, best checkpoint by validation loss (= the last). 5.1 h on the H100.",
        "**训练：**在 74,688 个训练样本上模仿教师的选择，从基座模型开始。学习率 2e-4，batch 16，2 个 epoch（9,336 步），3% 预热，按验证 loss 保留最好的检查点（就是最后一步）。H100 上 5.1 小时。"),
      t("**Teacher agreement:** 84.0% (validation loss 0.219). Always answering the most common action number gives 25.6%; a Qwen3-4B smoke run reached 56%.",
        "**和教师的一致率：**84.0%（验证 loss 0.219）。永远回答最常见的编号只有 25.6%；Qwen3-4B 的试跑是 56%。"),
      t("**Held-out fights:** −0.291 (teacher −0.273), paired −0.018 ± 0.010; 90.8% survived, the same as the teacher; agreement on its own play 84.1%.",
        "**留出战斗：**−0.291（教师 −0.273），配对差 −0.018 ± 0.010；存活 90.8%，和教师相同；自己对局中的一致率 84.1%。"),
      t("**Full runs:** 4 wins of 50 (8%), mean floor 33.3.", "**完整对局：**50 局通关 4 局（8%），平均 33.3 层。"),
    ] },

    { h2: t("3.2 grpo14b-r2: fight-level GRPO", "3.2 grpo14b-r2：整场战斗级 GRPO") },
    { bullets: [
      t("**Training:** starts from sft14b, which is also the KL reference. Each round plays 48 saved training fights (half of them elite or boss fights) 8 times each from the same start at temperature 1.0. The fight reward is normalised within each group of 8 and given to every decision of that fight; PPO-style clipping 0.2, KL weight β 0.04, lr 2e-5, one epoch. A round has about 6,000 decision rows, and 37–40 of the 48 groups have any reward spread. About 1 h per round.",
        "**训练：**从 sft14b 开始，sft14b 也是 KL 参照。每一轮拿 48 场训练战斗存档（一半是精英或 Boss 战），每场从同一起点以温度 1.0 打 8 次。战斗奖励在 8 次一组内归一化，然后分给这场战斗的每个决策；PPO 式裁剪 0.2，KL 权重 β 0.04，学习率 2e-5，1 个 epoch。每轮约 6,000 条决策数据，48 组里有 37–40 组奖励有差别。每轮约 1 小时。"),
      t("**Held-out fights after 2 rounds:** −0.298, paired with sft14b −0.007 ± 0.009. KL to the reference only 0.017: the policy barely moved.",
        "**两轮后的留出战斗：**−0.298，和 sft14b 配对差 −0.007 ± 0.009。和参照的 KL 只有 0.017：策略几乎没变。"),
      t("**Other settings tried:** 4 rounds −0.299; lr 1e-4 (2 rounds) −0.307 with agreement down to 78.6%; temperature 0.7, β 0.1, lr 1e-4 (2 rounds) −0.316 (paired −0.025 ± 0.011, KL spikes). A larger step moves the policy, but not toward better play.",
        "**试过的其他设置：**4 轮 −0.299；学习率 1e-4（2 轮）−0.307，一致率降到 78.6%；温度 0.7、β 0.1、学习率 1e-4（2 轮）−0.316（配对差 −0.025 ± 0.011，KL 出现尖峰）。步子大了策略会变，但不会变好。"),
      t("**Full runs (r2):** 5 wins (10%), mean floor 33.1.", "**完整对局（r2）：**通关 5 局（10%），平均 33.1 层。"),
    ] },

    { h2: t("3.3 dagger14b-d1: DAgger", "3.3 dagger14b-d1：DAgger") },
    { bullets: [
      t("**Training:** sft14b played 700 saved training fights (half elite or boss); the teacher labelled all 13,717 states the student reached. Fine-tuned from sft14b on these plus as many original SFT examples (27,434 in all), lr 1e-4, one epoch, last checkpoint.",
        "**训练：**让 sft14b 打 700 场训练战斗存档（一半是精英或 Boss 战），教师给学生走到的全部 13,717 个状态打标签。在这些样本加上等量的原始 SFT 样本（共 27,434 个）上从 sft14b 继续微调，学习率 1e-4，1 个 epoch，保留最后的检查点。"),
      t("**Diagnosis:** on its own states the student agreed with the teacher 85.2% of the time, against 84.0% on the teacher's states. There is no covariate shift for DAgger to fix.",
        "**诊断：**在学生自己走到的状态上，和教师的一致率是 85.2%，在教师的状态上是 84.0%。也就是说不存在 DAgger 要解决的分布偏移。"),
      t("**Results:** agreement 83.7%; held-out −0.298, paired −0.007 ± 0.010; full runs 5 wins (10%), mean floor 32.0.",
        "**结果：**一致率 83.7%；留出战斗 −0.298，配对差 −0.007 ± 0.010；完整对局通关 5 局（10%），平均 32.0 层。"),
    ] },

    { h2: t("3.4 branch14b-r1: single-decision branch GRPO", "3.4 branch14b-r1：单决策分支 GRPO") },
    { bullets: [
      t("**Training data:** 400 decisions taken from recorded fights of the student. At each one the fight is replayed exactly up to that decision, up to 6 candidate actions are tried, and the teacher plays the rest of the fight after each. Each candidate's fight reward gives its advantage (r − mean) / max(std, 0.05). 307 groups had a reward spread (1,744 rows), 72 had none, 21 replays diverged. No GPU is needed for this step.",
        "**训练数据：**从学生打过的战斗记录里取 400 个决策。在每个决策处，把战斗精确重放到这一步，试最多 6 个候选动作，每个候选之后由教师把这场战斗打完。每个候选的战斗奖励给出它的优势 (r − 平均) / max(标准差, 0.05)。307 组奖励有差别（1,744 条数据），72 组没有，21 次重放出现偏差。这一步不需要 GPU。"),
      t("**Training:** one GRPO update from sft14b, lr 5e-5, 3 epochs, β 0.04, clipping 0.2 (KL to sft14b 0.37, clip fraction 33%).",
        "**训练：**从 sft14b 做一次 GRPO 更新，学习率 5e-5，3 个 epoch，β 0.04，裁剪 0.2（和 sft14b 的 KL 0.37，裁剪比例 33%）。"),
      t("**What it measured:** at 212 decisions where the student disagreed with the teacher, the student's choice scored the same as the teacher's in 63% of cases (within 0.05 in 77%), worse by more than 0.05 in 14%, better in 9%. The worst 10% of disagreements carried 86% of the total loss.",
        "**顺带测出的结果：**在学生和教师选得不一样的 212 个决策上，学生的选择 63% 和教师得分一样（77% 相差不到 0.05），14% 差 0.05 以上，9% 反而更好。最差的 10% 分歧占了全部损失的 86%。"),
      t("**Results:** held-out −0.297, paired −0.006 ± 0.005 (72% of fights played identically); full runs 5 wins (10%), mean floor 33.6.",
        "**结果：**留出战斗 −0.297，配对差 −0.006 ± 0.005（72% 的战斗打法完全相同）；完整对局通关 5 局（10%），平均 33.6 层。"),
    ] },

    { h2: t("3.5 sft14b_fx: SFT with action effects in the prompt", "3.5 sft14b_fx：提示词带动作效果的 SFT") },
    { bullets: [
      t("**Change:** the same examples and recipe as sft14b, but every action in the prompt carries its simulated immediate result: enemy HP, block and powers, kills, your block, HP and energy, cards drawn or exhausted, and for End turn the attack damage you will take. The simulation uses bottled_ai's battle calculator on the logged state (`agent/combat_effects.py`). Checked against the next logged state on 57,328 plays: 96.5% exact, 99.6% within 2 points. Prompts grow by 26% (mean 453 tokens).",
        "**改动：**样本和训练方法都和 sft14b 一样，只是提示词里每个动作后面都写上模拟出的即时结果：敌人血量、格挡和能力变化、是否击杀，你的格挡、血量和能量，抽牌或消耗了几张牌，结束回合则写出你会受到的攻击伤害。模拟用的是 bottled_ai 的战斗计算器，输入是记录下来的状态（`agent/combat_effects.py`）。用 57,328 次出牌后的真实状态核对：96.5% 完全一致，99.6% 误差在 2 以内。提示词变长 26%（平均 453 个 token）。"),
      t("**Training:** learned faster than sft14b at every checkpoint (table below); final teacher agreement 86.6% (loss 0.189). 6.4 h on the H100.",
        "**训练：**每个检查点都比 sft14b 学得快（见下表）；最终和教师的一致率 86.6%（loss 0.189）。H100 上 6.4 小时。"),
      t("**Held-out fights:** −0.291, paired with sft14b +0.000 ± 0.009; agreement on its own play 87.3%. Normal and elite fights slightly better, boss fights worse (−0.838 against −0.801).",
        "**留出战斗：**−0.291，和 sft14b 配对差 +0.000 ± 0.009；自己对局中的一致率 87.3%。普通战和精英战略好，Boss 战更差（−0.838 对 −0.801）。"),
      t("**Full runs:** 6 wins (12%), mean floor 33.8. Against sft14b +0.6 ± 1.8 floors, seeds only one of them won 3 against 1 (p = 0.63): no significant difference.",
        "**完整对局：**通关 6 局（12%），平均 33.8 层。和 sft14b 比多 0.6 ± 1.8 层，只有一方通关的种子 3 比 1（p = 0.63）：没有显著差别。"),
    ] },
    { table: {
      head: [t("Step", "步数"), t("sft14b agreement / loss", "sft14b 一致率 / loss"), t("sft14b_fx agreement / loss", "sft14b_fx 一致率 / loss")],
      rows: [
        ["1,167", "65.3% / 0.453", "74.5% / 0.350"],
        ["2,334", "73.2% / 0.357", "77.6% / 0.338"],
        ["3,501", "76.4% / 0.318", "80.6% / 0.278"],
        ["4,668", "77.7% / 0.292", "82.9% / 0.241"],
        ["5,835", "80.7% / 0.262", "84.3% / 0.222"],
        ["7,002", "82.7% / 0.237", "85.8% / 0.200"],
        ["8,169", "83.0% / 0.221", "86.4% / 0.195"],
        ["9,336", "83.5% / 0.216", "86.9% / 0.188"],
      ] } },
    { p: t("(The same 2,000 validation examples at every checkpoint.)", "（每个检查点都用同样的 2,000 个验证样本。）") },

    { h1: t("4. Results", "4. 结果") },
    { h2: t("4.1 Held-out fights (240 fights)", "4.1 留出战斗（240 场）") },
    { table: {
      head: [t("Policy", "策略"), t("Reward", "奖励"), t("vs sft14b", "比 sft14b"), t("vs teacher", "比教师"),
             t("Survived", "存活"), t("HP lost", "失血"), t("Boss", "Boss 战"), t("Agreement", "一致率")],
      rows: [
        [t("teacher", "教师"), "−0.273", "+0.018 ± 0.010", "—", "90.8%", "12.8%", "−0.808", "100%"],
        ["sft14b", "−0.291", "—", "−0.018 ± 0.010", "90.8%", "14.6%", "−0.801", "84.1%"],
        ["grpo14b-r2", "−0.298", "−0.007 ± 0.009", "−0.025 ± 0.013", "90.8%", "15.4%", "−0.801", "83.7%"],
        ["dagger14b-d1", "−0.298", "−0.007 ± 0.010", "−0.025 ± 0.013", "90.8%", "15.3%", "−0.825", "83.0%"],
        ["branch14b-r1", "−0.297", "−0.006 ± 0.005", "−0.024 ± 0.010", "90.4%", "14.6%", "−0.828", "82.9%"],
        ["sft14b_fx", "−0.291", "+0.000 ± 0.009", "−0.017 ± 0.012", "90.4%", "14.0%", "−0.838", "87.3%"],
        ["grpo14b-r4", "−0.299", "−0.008 ± 0.010", "−0.025 ± 0.014", "90.0%", "14.3%", "−0.842", "83.1%"],
        ["grpo14b-lr1e4-r2", "−0.307", "−0.016 ± 0.010", "−0.034 ± 0.013", "90.4%", "16.1%", "−0.836", "78.6%"],
        ["grpo14b-t07b01-r2", "−0.316", "−0.025 ± 0.011", "−0.043 ± 0.013", "88.8%", "14.9%", "−0.855", "77.6%"],
        [t("random", "随机"), "−0.981", "−0.690 ± 0.035", "−0.708 ± 0.035", "45.4%", "28.2%", "−1.455", "21.4%"],
        [t("always end turn", "永远结束回合"), "−1.484", "−1.193 ± 0.029", "−1.211 ± 0.029", "1.3%", "24.3%", "−1.500", "0.2%"],
      ] } },
    { p: t("Reward is the mean fight reward; the comparisons are paired by fight (± standard error). HP lost is in % of max HP over the fights won. Agreement is the share of the policy's own decisions where the teacher would have chosen the same action.",
           "奖励是平均战斗奖励；比较按场配对（± 标准误）。失血是赢下的战斗里损失的血量占最大血量的百分比。一致率是在策略自己的决策中，教师会做出相同选择的比例。") },

    { h2: t("4.2 Full runs (50 fixed seeds)", "4.2 完整对局（50 个固定种子）") },
    { table: {
      head: [t("Policy", "策略"), t("Wins", "通关"), t("Win rate (95% CI)", "胜率（95% 区间）"), t("Mean floor", "平均层数"),
             t("Floors vs teacher", "比教师层数"), t("Only teacher won / only this won (p)", "只有教师赢 / 只有它赢（p）"), t("Floors vs sft14b", "比 sft14b 层数")],
      rows: [
        [t("teacher", "教师"), "13", "26% (16–40%)", "38.3 ± 1.7", "—", "—", "+5.0 ± 1.9"],
        ["sft14b", "4", "8% (3–19%)", "33.3 ± 1.8", "−5.0 ± 1.9", "10 / 1 (0.012)", "—"],
        ["grpo14b-r2", "5", "10% (4–21%)", "33.1 ± 1.8", "−5.2 ± 1.9", "10 / 2 (0.039)", "−0.1 ± 1.1"],
        ["dagger14b-d1", "5", "10% (4–21%)", "32.0 ± 1.7", "−6.3 ± 1.9", "10 / 2 (0.039)", "−1.3 ± 1.5"],
        ["branch14b-r1", "5", "10% (4–21%)", "33.6 ± 1.7", "−4.7 ± 1.8", "9 / 1 (0.021)", "+0.3 ± 1.6"],
        ["sft14b_fx", "6", "12% (6–24%)", "33.8 ± 1.8", "−4.5 ± 1.8", "9 / 2 (0.065)", "+0.6 ± 1.8"],
      ] } },
    { p: t("Where the runs ended. Act bosses are on floors 16, 33 and 50, and most deaths happen there:",
           "对局在哪里结束。每一幕的 Boss 在第 16、33、50 层，大多数死亡都发生在那里：") },
    { table: {
      head: [t("Policy", "策略"), t("Reached act 2", "到达第 2 幕"), t("Reached act 3", "到达第 3 幕"),
             t("Won after reaching act 3", "到第 3 幕后通关"), t("Deaths on floor 16 / 33 / 50", "死于第 16 / 33 / 50 层")],
      rows: [
        [t("teacher", "教师"), "90%", "46%", "57%", "4 / 20 / 7"],
        ["sft14b", "78%", "32%", "25%", "9 / 18 / 9"],
        ["grpo14b-r2", "74%", "34%", "29%", "11 / 18 / 7"],
        ["dagger14b-d1", "76%", "28%", "36%", "10 / 19 / 4"],
        ["branch14b-r1", "78%", "32%", "31%", "9 / 20 / 6"],
        ["sft14b_fx", "80%", "32%", "38%", "8 / 21 / 7"],
      ] } },

    { h1: t("5. Analysis", "5. 分析") },
    { bullets: [
      t("**Small per-fight losses add up.** The models lose 0.017–0.025 reward per fight to the teacher, roughly 2% of max HP. A run that reaches the last boss has about 25 fights and HP carries over, so the models reach the bosses weaker. They fall behind at the first boss (74–80% reach act 2 against 90%) and win less often once in act 3 (25–38% against 57%).",
        "**单场的小损失会累积。**模型每场比教师少 0.017–0.025 奖励，大约是 2% 的最大血量。一局打到最后一个 Boss 大约要 25 场战斗，血量会带到下一场，所以模型到 Boss 时更虚弱。第一个 Boss 就开始掉队（到达第 2 幕的比例 74–80%，教师 90%），进了第 3 幕后通关率也更低（25–38%，教师 57%）。"),
      t("**The student does not drift.** Agreement is 84% on teacher states and 85% on the student's own states, so the student does not end up in unfamiliar states. Most disagreements are harmless; the costly ones are few and mostly in boss fights.",
        "**学生没有走偏。**在教师的状态上一致率 84%，在学生自己的状态上 85%，说明学生并没有走进陌生的状态。大多数分歧无害，代价大的分歧很少，而且主要在 Boss 战。"),
      t("**Why the RL variants did not help.** Fight-level GRPO gives one reward to about 30 decisions, with about 40 informative groups per round, which is too little signal to find the few costly decisions. Branch GRPO targets single decisions, but most sampled decisions are harmless ones, and one update on 1,744 rows changed the policy very little.",
        "**强化学习为什么没起作用。**整场战斗级 GRPO 让约 30 个决策共享一个奖励，每轮只有约 40 组有信息，信号太少，找不到那几个代价大的决策。分支 GRPO 针对的是单个决策，但抽到的决策大多是无害的，而且只在 1,744 条数据上更新了一次，策略几乎没变。"),
      t("**Why action effects did not help.** They show one step ahead, which the models had mostly learned already. The costly decisions need the whole turn (the order of several cards) or several turns, which the teacher gets from its search.",
        "**动作效果为什么没起作用。**它只告诉模型往前一步的结果，而这些模型大多已经学会了。代价大的决策需要看整个回合（几张牌的出牌顺序）甚至好几个回合，教师靠搜索得到这些。"),
      t("**Per-fight numbers hide the gap.** All learned policies are within 0.025 reward of the teacher per fight but win only a third to half as often. Full runs are needed to rank policies, and even 50 seeds only separate differences of about 4 floors.",
        "**单场指标掩盖了差距。**所有学出来的策略每场离教师都不到 0.025 奖励，胜率却只有教师的三分之一到一半。给策略排名必须看完整对局，而且即使 50 个种子，也只能分辨出约 4 层以上的差别。"),
    ] },
    { h2: t("Limitations", "局限") },
    { bullets: [
      t("One training run per model and 50 evaluation seeds: differences under about 4 floors are not resolved.", "每个模型只训练了一次，评测只有 50 个种子：小于约 4 层的差别分辨不出来。"),
      t("Only Ironclad at Ascension 0; non-combat decisions are always the bot's.", "只测了铁甲战士进阶 0；非战斗决策一直由 bot 来做。"),
      t("Replays are nearly but not fully deterministic (230 of 240 fights).", "重放几乎但不完全确定（240 场里 230 场一致）。"),
    ] },

    { h1: t("6. Next steps", "6. 下一步") },
    { numbers: [
      t("Show more than one step: the outcome of whole-turn play orders in the prompt, or let the model call the simulator as a tool.", "给模型看不止一步的结果：在提示词里写出整回合出牌顺序的结局，或者让模型把模拟器当作工具调用。"),
      t("Weight training by cost: use the branch measurements to train mainly on decisions where the choice matters, especially in boss fights.", "按代价加权训练：用分支测出的代价，主要训练那些选择真正影响结果的决策，尤其是 Boss 战。"),
      t("More evaluation seeds to resolve smaller differences between models.", "增加评测种子数，以分辨模型之间更小的差别。"),
    ] },

    { h1: t("7. Timeline", "7. 时间线") },
    { table: {
      head: [t("Date (2026)", "日期（2026）"), t("Step", "进展")],
      rows: [
        [t("Nov 14", "11 月 14 日"), t("Pipeline verified in the game; teacher data collection started.", "数据管线在游戏里验证通过；开始采集教师数据。")],
        [t("Nov 27", "11 月 27 日"), t("Held-out fight set, baselines, GRPO loop.", "留出战斗集、基线、GRPO 循环。")],
        [t("Nov 28–29", "11 月 28–29 日"), t("sft14b on the H100; GRPO (3 settings); DAgger; branch GRPO; full-run evaluation of five policies.", "在 H100 上训练 sft14b；GRPO（3 种设置）；DAgger；分支 GRPO；五个策略的完整对局评测。")],
        [t("Nov 29–30", "11 月 29–30 日"), t("Action effects in the prompt: sft14b_fx trained and evaluated.", "提示词加入动作效果：训练并评测 sft14b_fx。")],
      ] } },

    { h1: t("8. Files and how to reproduce", "8. 文件与复现") },
    { table: {
      head: [t("Path", "路径"), t("Contents", "内容")],
      rows: [
        ["`models/<name>/`", t("One folder per model: README, training arguments, training log, LoRA config, results.", "每个模型一个文件夹：说明、训练参数、训练日志、LoRA 配置、结果。")],
        ["`data/eval/report_heldout.json`", t("Held-out summary of every policy, paired with sft14b and with the teacher.", "所有策略的留出战斗汇总，分别和 sft14b、教师配对比较。")],
        ["`data/eval/heldout_per_fight.csv`", t("Reward of every policy in every held-out fight.", "每个策略在每场留出战斗中的奖励。")],
        ["`data/eval/report_full.json`", t("Full-run summary of the six policies.", "六个策略的完整对局汇总。")],
        ["`data/eval/full_runs_per_seed.csv`", t("Floor and win of every policy on every seed.", "每个策略在每个种子上的层数和是否通关。")],
        ["`data/eval/fights.jsonl`, `seeds_full50.txt`", t("The held-out fights and the 50 seeds.", "留出战斗集和 50 个种子。")],
      ] } },
    { code: [
      "python agent/eval_report.py --names teacher sft14b sft14b_fx --ref sft14b      # held-out summary",
      "python agent/full_report.py --names full-teacher full-sft14b --ref full-teacher # full-run summary",
      "python scripts/full_eval.py --models sft14b_fx=runs/sft14b_fx \\",
      "    --agent-extra sft14b_fx=--prompt-effects --held-out --remote root@HOST --ssh-port PORT \\",
      "    --instances 1 2 3 4 5 6 7 8 9 10 11 12                                     # evaluate an adapter",
    ] },
    { p: t("The raw game logs (held-out decisions of the LLM policies, 112 MB; full runs, 269 MB) and the win videos stay on the training machine because the Git LFS quota is small; the CSV files above hold every result.",
           "原始游戏日志（LLM 策略的留出战斗决策 112 MB，完整对局 269 MB）和通关录像留在训练机上，因为 Git LFS 配额很小；上面的 CSV 文件包含了全部结果。") },

    { h1: t("9. Third-party code and credits", "9. 第三方代码与出处") },
    { bullets: [
      t("**bottled_ai** (github.com/xaved88/bottled_ai), MIT License, Copyright (c) 2024 Logan Bentley & Robert Aiking. It is the teacher, it plays every non-combat decision, and its battle calculator computes the action effects of section 3.5. It is included as a git submodule at commit 7b47a87, **unmodified**; our code only imports it, and no bottled_ai source is copied into this repository. The teacher's strength is bottled_ai's work, not ours.",
        "**bottled_ai**（github.com/xaved88/bottled_ai），MIT 许可证，Copyright (c) 2024 Logan Bentley & Robert Aiking。它是教师，负责所有非战斗决策，第 3.5 节的动作效果也是用它的战斗计算器算出来的。它以 git 子模块的形式引入，固定在提交 7b47a87，**没有任何修改**；我们的代码只是导入它，仓库里没有复制任何 bottled_ai 的源代码。教师的强度是 bottled_ai 作者的成果，不是我们的。"),
      t("**Slay the Spire** is © Mega Crit. No game files are in this repository; you need your own copy of the game.",
        "**杀戮尖塔**版权归 Mega Crit 所有。仓库里没有任何游戏文件，需要自己拥有正版游戏。"),
      t("**ModTheSpire, BaseMod and Communication Mod** are loaded from the Steam Workshop and are not included here.",
        "**ModTheSpire、BaseMod 和 Communication Mod** 从 Steam 创意工坊加载，不包含在本仓库中。"),
      t("**Qwen3-14B** (Qwen team, Alibaba Cloud) is the base model under the Apache 2.0 licence; our adapters are LoRA weights on top of it.",
        "**Qwen3-14B**（阿里云通义千问团队）是基座模型，采用 Apache 2.0 许可证；我们的 adapter 是在它之上训练的 LoRA 权重。"),
    ] },
  ];
}

// ---------------------------------------------------------------- rendering --------------
function render(lang) {
  const t = (en, zh) => (lang === "en" ? en : zh);
  const cell = (s) => String(s).replace(/\|/g, "\\|");
  const out = [];
  for (const b of content(t)) {
    if (b.title) out.push("# " + b.title, "");
    else if (b.meta) out.push("_" + b.meta + "_", "");
    else if (b.h1) out.push("## " + b.h1, "");
    else if (b.h2) out.push("### " + b.h2, "");
    else if (b.p) out.push(b.p, "");
    else if (b.bullets) out.push(...b.bullets.map((s) => "- " + s), "");
    else if (b.numbers) out.push(...b.numbers.map((s, i) => (i + 1) + ". " + s), "");
    else if (b.code) out.push("```text", ...b.code, "```", "");
    else if (b.table) {
      out.push("| " + b.table.head.map(cell).join(" | ") + " |");
      out.push("|" + b.table.head.map(() => "---").join("|") + "|");
      for (const r of b.table.rows) out.push("| " + r.map(cell).join(" | ") + " |");
      out.push("");
    }
  }
  return out.join("\n");
}

for (const [lang, name] of [["en", "EXPERIMENTS.md"], ["zh", "EXPERIMENTS_ZH.md"]]) {
  const text = render(lang);
  fs.writeFileSync(path.join(__dirname, name), text, "utf8");
  console.log("wrote", path.join(__dirname, name), text.length, "chars");
}
