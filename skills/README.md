# Project Skills

本目录存放随 `LiveInfer` 项目一起发布的通用推理优化 Agent Skill 包，任何编码模型或 Agent 框架（Claude Code、Codex、Cursor、Antigravity、自定义 RSI harness 等）均可直接读取或挂载使用。

## 可用 Skill

| Skill | 路径 | 适用场景 |
|---|---|---|
| **`infer-rsi-optimizer`** | [`skills/infer-rsi-optimizer/SKILL.md`](./infer-rsi-optimizer/SKILL.md) | 零热路径损耗的 LLM 推理引擎闭环自进化（Profile + Roofline → 10k BF16 微测 → 亚秒级热更 → 768-token 严格 Bit-Exact 门禁 → 配对 A/B → 干净回写） |

### 目录结构
```text
skills/
├── README.md
└── infer-rsi-optimizer/
    ├── SKILL.md                           # 主执行手册（7 条铁律 + 6 步闭环 RSI 流程）
    ├── scripts/
    │   └── rsi_eval.py                    # 零依赖评测脚本（baseline / eval / paired-ab）
    └── references/
        ├── optimization-playbook.md       # GPU 算子与系统优化实战手册 + Triton 0-ULP 避坑清单 + 反模式表
        └── hotreload-protocol.md          # 热更控制面协议（Rung 0/1/2/Pinned、AST DAG、HTTP/CLI、回滚规范）
```

## 如何在不同模型/框架中使用

1. **直接喂给任意编码模型 / 自定义 RSI 代理**：
   在提示词中要求模型先读取 `skills/infer-rsi-optimizer/SKILL.md`（按需查阅 `references/`），并调用 `liveinfer-ctrl`（或 `python3 -m liveinfer.cli`）与 `skills/infer-rsi-optimizer/scripts/rsi_eval.py` 完成闭环迭代。
2. **在支持 Skill 目录的 Agent 中挂载（按需链接或复制）**：
   - Claude Code：复制到 `.claude/skills/infer-rsi-optimizer/` 或 `~/.claude/skills/infer-rsi-optimizer/`
   - Codex：复制到 `~/.codex/skills/infer-rsi-optimizer/`
   - Antigravity：复制到 `.agents/skills/infer-rsi-optimizer/`
