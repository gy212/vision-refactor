# Python / CLI / AST 技术栈边界样例包

本文件是 Python / CLI / AST 静态分析技术栈具象边界、踩坑样例与静态门禁实操细则的唯一事实来源（SSOT），同时承接 `specs/engineering_contract.md`（测试契约 `R-TEST` 与第 4 节 Python / pytest 适配器实操细则）及 `specs/review_contract.md`（代码级证伪）的单向引用。其他技术栈可按同类结构新增独立样例包。

## 1. 外部协议与 Shell / Hook / OS 边界

- **宿主 Hook 协议字段与退出码真值**：
  - 严格核对宿主真实 JSON 载荷与返回契约（例如 Antigravity 的 `toolCall` / 放行 `{"decision": "ask"}` 与拦截 `{"decision": "deny", "reason": "..."}`；Claude Code 的 `tool_input` / 放行 `{}` 与拦截 `{"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": "..."}}`；Codex 的放行 `{"allow": true, "action": "proceed"}` 与拦截 `action: "block"|"intercept"` + `decision: "block"` + `hookSpecificOutput`）。
  - 严禁自造 `approve` 等虚构字段，严禁在 Antigravity 放行路径返回越权跳过宿主用户确认弹窗的 `{"decision": "allow"}`，且必须同步推翻保护假协议字段的同谋测试。
- **Shell 只读快路径绕过**：
  - 除主命令名外，必须覆盖 `>` / `>>` 输出重定向、管道写入与未闭合引号，防止写操作借只读快路径绕过拦截。
- **Bash 退出码捕获时机**：
  - `if ...; then ...; fi` 语句返回已执行分支中最后一条命令的退出状态，无分支命中且无 `else` 时返回 `0`；因此失败条件的退出状态可能被整个 `if` 的退出码掩盖，须在失败点立刻捕获原始失败退出码，不得在块外事后读取 `$?`。
- **解释器优先级与虚拟环境软链接**：
  - 显式指定解释器时须防全局 `$PATH` 旧命令劫持。
  - 保留虚拟环境入口软链接路径必须使用 `os.path.abspath`，严禁使用解引用破坏 venv 隔离的 `Path.resolve()`。
- **多用户共享目录安全**：
  - 共享临时目录或跨进程状态文件落盘时，必须校验目录属主（`uid`）、收紧权限位（`0700` / `0600`）并防止预置软链接借原子替换覆盖任意文件。

## 2. 语法词法与导入等价变体

- **Python 导入语法全集**：
  - AST 导入规则除检查 `import a.b` 外，必须同时穿透 `from a import b`、相对导入 `from . import b` / `from .. import b` 的子项列表（`imp.names`）以及嵌套属性访问链，避免只查包基名而放行子模块跨层违规或私有符号访问。
- **CLI 参数等价形式**：
  - 同时验证空格分隔（`--opt val`）、等号连接（`--opt=val`）与等价短参数（`-o val`），避免仅按空格拆分而漏判。
- **词法切分替代子串误伤**：
  - 命令与参数识别须用 `shlex` 等词法切分替代裸子串匹配，覆盖单双引号字面量（如 `echo 'pytest'`、`grep "md5sum"` 不触发误拦截）与未闭合引号回退路径。

## 3. 路径坐标系与过滤对偶

- **相对扫描根路径匹配**：
  - 忽略目录与排除模式必须基于 `relative_to(root)` 且严格区分目录段与文件名，严禁拿绝对路径 `parts` 匹配忽略词——否则项目位于 `/work/test/...` 等含同名祖先目录时会导致全仓静默空跑漏检。
- **包布局与映射双向对偶**：
  - **防漏扫**：同时覆盖常规包布局、仓库根目录单文件模块，以及 `src/` 布局（显式区分含 `src/__init__.py` 与不含 `src/__init__.py`，避免残留 `src.` 前缀导致分层规则失配）。
  - **防误判**：禁止将短层名无差别拼接至所有顶层包，防止把合法同名业务子模块（如 `api/db.py`）误判为底层逆向依赖。
- **共享配置可移植性与求值时机**：
  - 入库共享配置（如 `.agents/hooks.json`、`.claude/settings.json`）默认写入可移植命令（如 `square hook ...`），严禁硬编码宿主机私有绝对路径。
  - 核查依赖当前工作目录或环境变量的配置是否在模块导入期被错误冻结为全局常量。

## 4. 有状态生命周期与 Python 类型陷阱

- **缓存与会话快照四态闭环**：
  - **创建与更新**：验证首次建基线落盘，以及目标文件改动后缓存正确失效并更新。
  - **删除（`unlink`）**：验证外部删除文件且其余存留文件 `mtime` 均未变化时，缓存指纹仍能准确失效而不误命中过期结果。
  - **连续二次重入**：验证连续执行不同命令或中途并发改动时，持久化逻辑不会错误覆写初始时间戳或初始文件快照基线。
- **Python 布尔与整型混淆陷阱**：
  - Python 中 `isinstance(True, int)` 为 `True`；校验整型配置项、行数预算或计数字段时必须显式排除 `bool`（`not isinstance(v, bool)`），防止布尔值混入整型语义。

## 5. Python / pytest 静态门禁与测试卫生实操边界

本节承接 `specs/engineering_contract.md` 第 4 节的 Python / pytest 静态门禁（`square check .`）细则；开关与阈值配置见 `.harness.json` 的 `rules` 段，当前本仓默认无基线文件走零违规模式。

### 5.1 Python 反模式与静态规则映射
- **结构与导出卫生**：
  - `mandatory_docstring`（`ERROR`）：非测试模块须有非空顶部 docstring 首句职责声明（仅检非空首句，不设连词黑名单）。
  - `pure_init`（`ERROR`）：`__init__.py` 仅允许 docstring、导入、`__all__`/`__version__` 与 `TYPE_CHECKING` 纯公共导出。
  - `junk_drawer`（`ERROR`）：严禁创建 `utils`、`helpers`、`common`、`misc` 杂物箱模块或目录。
  - `mechanical_slicing`（`ERROR`）：严禁使用 `part2`、`step1`、`_impl` 等无领域语义的机械切片命名。
- **依赖边界、原语单入口与预算棘轮**：
  - `layering`（`ERROR`）：强制单向分层依赖（本仓含 L1 `config` 与 `ast` 双向隔离）；仅当 `.harness.json` 中 `allowed_layers` 非空时激活。
  - `import_cycles`（`ERROR`）：基于 Tarjan 算法拦截模块级循环导入。
  - `private_symbols`（`ERROR`）：生产模块严禁跨模块导入或访问外部 `_` 私有符号与属性。
  - `primitives_single_entry`（`ERROR`）：收敛原子文件替换（`atomic_io_allowed_paths`）与子进程调用（`subprocess_allowed_paths`）至单一授权入口；仅当至少一项白名单配置非空时激活。
  - `module_budget`（`WARNING`/`ERROR`）与 `function_budget`（`ERROR`）：非测试模块默认 600 行预警、800 行阻断；非测试函数/方法默认 100 行阻断。
  - `ratchet_regression`（`ERROR`）：存量迁移棘轮，按指纹锁定既有基线与上限（`baseline_path` / `ratchet_ceiling`），只减不增；仅当基线文件存在时激活。

### 5.2 三条复合规则实际产出的 14 个 CLI 子规则名索引
- **`fail_fast`（2 项阻断 `ERROR`）**：
  - `fail_fast_defensive_getattr`：生产代码用 `getattr` / `__dict__.get` 窥探 `_` 私有属性。
  - `fail_fast_silent_swallowing`：生产代码宽泛 `except` 静默吞异常。
- **`anti_cheat_compression`（4 项阻断 `ERROR`）**：
  - `anti_cheat_compression.semicolon_chaining`：使用分号 `;` 强行拼接多条语句。
  - `anti_cheat_compression.nested_ternary`：嵌套三元条件表达式。
  - `anti_cheat_compression.single_line_compound`：把 `if` / `for` / `def` 等复合语句体强压至单行。
  - `anti_cheat_compression.monstrous_comprehension`：超限推导式（`>2` 生成器、`>2` 过滤、`>3` 总子句，或 `>=3` 总子句折叠在单行）。
- **`test_contract`（3 项阻断 `ERROR` + 5 项预警 `WARNING`）**：
  - **3 项阻断（`ERROR`）**：
    - `test_quota_padding`：docstring / 注释硬编码条数配额（如 `Total: Exactly N tests`）或顶层 `TIER_QUOTAS` 常量。
    - `test_private_import`：测试侧跨模块导入 `_` 私有符号，或用 `getattr(obj, "_...", default)` 兜底探测私有属性。
    - `test_vacuous_assertion`：恒真断言（`assert True`、`1 == 1`）或缺少断言与 `raises`/`warns` 校验的空壳 `test_*` 函数。
  - **5 项预警（`WARNING`）**：
    - `test_ephemeral_naming`：按迭代轮次或临时探针命名的孤立测试脚本（如 `test_round2.py`、`test_probe.py`）。
    - `test_module_budget`：单个测试模块超过预警阈值（默认 `warn_test_module_lines = 800` 行）。
    - `test_private_access`：测试内直接调用 `._{method}()` 私有方法。
    - `test_raw_doc_assertion`：测试内通过文件 I/O 直读文档做字面断言，预警清单涵盖全部 5 类：`specs/**/*.md`、`AGENTS.md`、`CLAUDE.md`、`README.md`、`PROJECT.md`。
    - `test_ungrounded_case`：未引用任何生产符号、自定义 fixture 或 `subprocess`/`importlib` 的零生产调用空转用例。

### 5.3 超 800 行测试文件的合法拆分规范
- 测试默认按被测领域单一归口至 `tests/unit/test_<domain>.py`；当某个领域测试文件因等价类与生命周期写全而逼近或超过 800 行预警线时，须**按被测领域子主题拆分**，每个新文件保持清晰、稳定的业务语义归口：
  - **正例**：将 `tests/unit/test_bootstrap.py` 按领域子主题拆为 `tests/unit/test_bootstrap_init.py`（初始化与托管块注入）与 `tests/unit/test_bootstrap_hooks.py`（宿主 Hook 安装与迁移），或将 `tests/unit/test_rules.py` 拆为 `tests/unit/test_rules_layering.py` 与 `tests/unit/test_rules_budget.py`。
  - **反例**：严禁按迭代轮次或临时探针新建 `test_bootstrap_round2.py`、`test_bootstrap_probe.py`（触发 `test_ephemeral_naming`），也严禁机械切分为 `test_bootstrap_part2.py`、`test_bootstrap_impl.py`。
