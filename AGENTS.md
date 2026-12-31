# AGENTS.md — vLLM-mars

> 面向 AI agent 与开发者：本仓库是什么、版本线与发布标识、如何编译与测试、实机关键坑。
> 本文件是仓内 mars 版本标识 / SDK 版本的唯一载体；README 只保留最低约束
> （`HTHPCC SDK ≥ X.Y.Z`），不出现 SDK 版本号与 mars 版本标识。

## 1. 仓库概述

- **项目**：vLLM（高吞吐 LLM 推理与服务引擎）的硬件插件形态——`vllm_mars` 插件包 +
  运行时补丁层（`vllm_mars/patch/`）让 vLLM 运行在 Mars GPU；vLLM host 以空设备模式
  源码构建（不从 PyPI 安装），生产路径内核由配套算子库 hcoplib 提供。
- **Mars 版本**：`vllm0.36.0-hpcc3.10.2.6`（main 线即 0.36.0 版本线，与 tag `v0.36.0` /
  Release / wheel 本地段一致；SDK 版本 3.10.2.6、torch 2.13.0）。
- **目标栈**：Mars HTHPCC（hpcc）；GPU 泛称 Mars GPU；cu-bridge 编译链
  （`nvcc`/`gnu` → `cucc` → `htcc`）。
- **迁移概要**：边界感知命名转换（厂商栈命名空间 → hpcc/mars，规则固化在本地技能）+
  补丁层平台适配，而非重写；权威规则表见 `mars-hpcc-vllm` 技能 `references/rules.json`。
- **分支**：`main`（最新移植版本线 = 0.36.0 线，2026-12-31 自 `v0.36.0-dev` 上移，
  老板裁决选项 A）+ 版本分支 `v0.30.0-dev` / `v0.32.0-dev` / `v0.33.0-dev` /
  `v0.34.0-dev` / `v0.35.0-dev` / `v0.36.0-dev` + 历史线 `0.10.2`；版本线详情见
  README「概述·版本」全矩阵。

## 审计记录

| 日期 | 场景 | 对象 | 结论 |
|---|---|---|---|
| 2026-12-31 | 推送前全树红线审计（audit.sh 全树模式） | main 线（README 上移重建 + AGENTS §1） | AUDIT PASS（禁串/CI/运维/型号/SDK 版本检查零真命中） |
| 2026-12-31 | 分支上移（老板 item 111 裁决选项 A） | main := v0.36.0-dev tip（force-push，仅 GitHub） | 前置核实 forks=1（qindj）经老板知悉接受；main 独有提交孤儿化经核实无损失 |

### 红线豁免台账

| 仓库 | 日期 | 场景 | 批准人 | 因由与处置 |
|---|---|---|---|---|
| vLLM-mars | 2026-12-31 | main 历史重写（force-push 上移至 0.36 线，「禁直推 main」红线豁免，作以后同类先例） | 老板（经 mzyuan 转达；item 111 裁决选项 A + 细化 msg_b7cf9bd8d415） | 因由：0.36.0 已发布、main 对齐已发布线；旧 main（vllm master 形态）与 v0.36.0-dev 为无共同祖先孤儿线，孤儿化提交经核实无代码损失（fused_moe oracle 两线逐字节一致、sparse_mla_cute 以 0.36 线为更新版本）。处置：备份 tag `archive/main-pre-upshift-862f003`（=862f003，仅 GitHub 端）在位、回退有路；forks=1（qindj/vLLM-mars）老板知悉、接受分叉、不代管；Gitee main 不同步中间态、待下次 tag/Release 自然追平 |

---

## Project skills and agents

Project workflows are stored in `.agents/` and can be read by any coding agent.
Use this file as the discovery entry point when the client does not automatically
discover `.agents/skills/`. Read the selected `SKILL.md` and follow its linked
references; load only workflows relevant to the user's request.

## Contribution and review responsibilities

- Before opening or updating a code review change, search the review system for
  open changes containing the issue number or short area keywords, and compare
  related recent commits and branches. If an equivalent change is already open,
  update or coordinate that change instead of opening a duplicate. If the
  approach is materially different, explain the difference.
- Do not submit a standalone change for a typo, isolated style fix or other
  mechanical cleanup. Bundle low-value cleanup with substantive work unless the
  user explicitly asks for the cleanup itself.
- A person must own and be able to explain the change end-to-end. AI tools may
  assist with the implementation and review, but they cannot be the accountable
  author. The human owner must review every changed line and run the required
  validation.
- Before opening or updating any pull request, including a draft, run
  `pre-commit run --all-files` against the final submitted tree. If hooks modify files,
  include those changes and rerun until the command passes with no uncommitted hook
  output. Record the exact command and passing result in the PR's validation evidence.
- State in the code review description that AI assistance was used. Include
  duplicate-work analysis when relevant, the validation commands and results,
  and model evaluation evidence when the change affects model output, accuracy
  or serving.
- Agent-created GitHub pull requests must use a completed copy of
  `.github/PULL_REQUEST_TEMPLATE.md`; free-form notes or `VALIDATION.md` are not
  acceptable substitutes. Prepare the filled body as `PR_BODY.md` in the run directory,
  check only statements that are true, and run the owning workflow's body validator
  before publication. The branch-port publisher enforces this template contract and
  reruns `pre-commit run --all-files` before the remote push.
- All PR descriptions must be written in English. Briefly state the validation method
  and provide concrete commands and results under `Validation`. Under `Details`, give a
  detailed explanation of the PR content: what changed, why it changed, the behavior,
  design decisions and tradeoffs.
- Public PR descriptions must not expose vendor/chip, private environment, internal
  path or credential details. A pending check must use only
  `- Pending verification: <affected behavior or claim>` under `Pending Verification`;
  do not disclose why verification was unavailable. Keep restricted evidence in private
  run state.
- User-visible changes must update the corresponding documentation in the same
  change. This includes CLI arguments, configuration fields, environment
  variables, supported models, hardware requirements, defaults and deprecations.
- If the requested work is duplicate or has no substantive purpose, stop and
  explain what is missing rather than producing a change to satisfy the request.

| Task | Skill |
| --- | --- |
| Independent staged/worktree/commit code review | [independent-review](.agents/skills/independent-review/SKILL.md) |
| Full upgrade or coordinated component upgrade | [vllm-mars-upgrade](.agents/skills/vllm-mars-upgrade/SKILL.md) |
| Cross-branch commit audit and interactive/daily source port | [vllm-mars-branch-port](.agents/skills/vllm-mars-branch-port/SKILL.md) |
| Independent branch-port adversarial review | [independent-reviewer](.agents/agents/independent-reviewer.md) + [branch-port profile](.agents/skills/vllm-mars-branch-port/references/reviewer-profile.md) |
| Upgrade environment preparation | [environment-check](.agents/skills/environment-check/SKILL.md) |
| Shared upgrade rules and tooling | [common-sense](.agents/skills/common-sense/SKILL.md) |
| New model adaptation and existing model compatibility | [model-adaptation](.agents/skills/model-adaptation/SKILL.md) |
| Attention backends and cache contracts | [attention-upgrade](.agents/skills/attention-upgrade/SKILL.md) |
| Native operators, csrc and build contracts | [csrc-upgrade](.agents/skills/csrc-upgrade/SKILL.md) |
| Registry, quantization and CustomOps | [registry-upgrade](.agents/skills/registry-upgrade/SKILL.md) |
| Monkey patches in `vllm_mars/patch/` | [patch-upgrade](.agents/skills/patch-upgrade/SKILL.md) |
| Reduced dummy or real-weight checkpoints | [vllm-mars-model-trim](.agents/skills/vllm-mars-model-trim/SKILL.md) |

The portable coordinator roles are:

- [independent-reviewer](.agents/agents/independent-reviewer.md) for fresh-context,
  read-only code reviews and workflow-supplied domain review profiles.
- [vllm-mars-upgrade](.agents/agents/vllm-mars-upgrade.md) for full or coordinated
  component upgrades.
- [vllm-mars-branch-port](.agents/agents/vllm-mars-branch-port.md) for interactive or
  pre-approved daily linear-matrix commit audits and source ports.

Clients with native subagent support may register these roles in their own
configuration; the Markdown files supply their instructions. Native agent registration
formats differ between clients.

Skills follow the `SKILL.md`, `references/`, `scripts/`, and optional `assets/`
layout. Existing `agents/openai.yaml` files are optional client metadata; the
workflow is defined by `SKILL.md`. Put reusable workflow helpers and their tests
inside the owning skill; keep general project tools and generated model examples
under `tools/`. Shared upgrade helpers belong to
`.agents/skills/common-sense/scripts/mars_upgrade/`, with their CLI
guide in [tooling.md](.agents/skills/common-sense/references/tooling.md).

Resolve command paths from the repository root; Markdown links are relative to
their containing file. Upgrade skills require their documented environment gate
for compatibility work. Maintaining these workflows or their tooling does not
itself start an upgrade or require that gate.

## Repository-local guidance

- Before editing a subtree, read the nearest `AGENTS.md` that applies to it.
  Then read the relevant project skill and its linked references. Do not start a
  domain-specific edit using only this root file.
- If repository instructions conflict with the requested change, stop and explain
  the conflict instead of silently choosing one rule.
- Changes to this file or the project skills must keep referenced paths valid and
  pass `markdownlint-cli2`. Do not weaken a validation gate to make an
  implementation pass.

## Development workflow

- Before installing or reinstalling vLLM or vLLM-mars from a checkout, remove
  all repository-local generated installation and packaging outputs from that
  checkout, including `build/`, `dist/`, `sdist/`, `.eggs/`, `*.egg-info/`,
  `cmake-build-*/`, `.deps/`, generated version metadata and stale wheel or
  source-distribution files. Do not rely on incremental install state to remove
  files generated by an older source version.
- Clean each framework checkout separately before its installation. Resolve and
  inspect the exact generated paths first, ensure they are inside the selected
  repository and are not tracked source, then remove only those paths. Do not use
  broad `git clean -fdx` cleanup, and do not remove the selected Python
  environment, model weights, user configuration or unrelated artifacts.
- Run Python, build and test commands against the interpreter selected for the
  supported mars image. Do not install dependencies into or validate the project
  with a host system Python. Apply
  [environment-check](.agents/skills/environment-check/SKILL.md) when preparing a
  compatibility upgrade.
- Both `python -m pip` and `uv pip --python <selected-python>` are supported entry
  points. Do not mix packages from different virtual or Conda environments.
- For native operators, csrc and build-contract work, read
  [csrc-upgrade](.agents/skills/csrc-upgrade/SKILL.md). Keep the native kernel
  provider and `USE_PRECOMPILED_KERNEL` setting consistent between build and
  runtime; CUDA-only build assumptions do not apply to HPCC.
- Preserve the target-upstream organization and style wherever a mars difference
  is not required. Add `NOTE(mars):` comments only for necessary platform
  differences, and put substantial design rationale in the model specification
  or durable review record rather than inline code.

### Coding style

- Match the surrounding code style and minimize comments. Prefer legible,
  self-documenting code, and keep required comments and docstrings brief and
  direct. Assume the reader is familiar with vLLM and mars.
- Let Ruff and `pre-commit` determine Python formatting. The configured Ruff
  policy ignores `E501`, so do not introduce unrelated rewrites solely to enforce
  an arbitrary line width.
- Use Google-style docstring sections (`Args:`, `Returns:` and `Raises:`) where
  those sections are needed. Do not add reStructuredText fields such as
  `:param:` or `:return:`.

### Commit attribution

The commit-message hook adds `Signed-off-by`. For AI-assisted work, also use an
`Assisted-by:` trailer when available; otherwise disclose the assistance in the
code review description.

## Running linters

Before committing in a checkout, install the configured Git hooks:

```bash
pre-commit install --hook-type pre-commit --hook-type commit-msg
```

The `pre-commit` hook validates changed files, and the `commit-msg` hook adds the
required sign-off trailer.

```bash
# Run all pre-commit hooks on staged files:
pre-commit run

# Run on all files:
pre-commit run --all-files

# Run a specific hook:
pre-commit run ruff-check --all-files
```

Run the relevant hooks on every change. Every pull request, including an update to an
open PR, requires `pre-commit run --all-files` to pass on the final submitted tree. Fix
all hook failures reported by that run and rerun until it passes. If hooks modify source,
include the changes in the submitted revision and refresh affected validation evidence.
