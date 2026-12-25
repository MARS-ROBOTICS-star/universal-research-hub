# Universal Research Hub v6.0

跨平台轻量化 AI 信息搜集、精选过滤与按需深度写作技能（Agent Skill），附带可选的本地混合检索引擎 `research-rag`（SQLite FTS5 + 可选稠密向量 RRF + 运行预算/防退化保护 + 无头 Mermaid 校验）与 40 项离线自动化测试。

## 为什么做 v6.0？

此前重型多波次工作流在真实双专题实测中暴露出过度工程化问题（32 个子代理、43 分钟、365 万新增输入、社区线索 406 → 4 流失、以及规划/执行双模型宿主死锁）。v6.0 将“搜集”和“写长文”彻底拆层：

| 维度 | 旧版重型多波次流 | v6.0 默认 `scout` 模式 |
| :--- | :--- | :--- |
| **子代理数** | 32（微调度 + 多写手 + 审稿） | **0（单主题）/ 最多 2（双主题并行，零嵌套）** |
| **默认耗时** | 40+ 分钟 | **2–5 分钟** |
| **社区线索留存** | 极易只剩少数引用进入正文 | **100% 自动落盘全量 `radar_index.md`** |
| **RAG / Embedding** | 默认强制切 550 字碎片并调云端向量 | **默认直接存干净全文 Markdown，按需启用 `research-rag`** |
| **默认交付物** | 强制 1.5–3.5 万字长文 | **核心速览 + Top 10–15 精读榜 + 1 跳外链树 + 全量雷达** |

## 目录结构

```text
universal-research-hub/
├── skill/                         # 便携 AI Agent Skill 本体
│   ├── SKILL.md                   # v6.0 主协议（默认 scout + 可选 deep）
│   ├── references/operations.md   # CLI 操作手册
│   └── scripts/
│       ├── scout.py               # 零 LLM 并发搜集、去重、1 跳外链挖掘与雷达渲染
│       ├── research_helper.py     # 线程安全多平台检索与正文提取工具
│       └── deep_research_workflow.py  # 可选深度工作流脚本（支持 collect_only 断点）
├── research-rag/                  # 可选本地混合 RAG、运行账本与风格范本库
│   ├── config.py / store.py / run_state.py / editorial.py / ...
│   ├── research-rag               # CLI 启动器
│   ├── requirements.txt
│   ├── visual/                    # 无头 Mermaid 语法校验器（Node.js）
│   └── tests/                     # 40 项离线回归与回放测试
├── .env.example
├── .gitignore
└── LICENSE
```

## 快速安装

### 1. 安装 Skill

```bash
ln -s "$(pwd)/skill" ~/.gemini/config/skills/universal-research-hub
```

### 2. 使用轻量 `scout` CLI（零 Embedding 依赖）

```bash
SCOUT=~/.gemini/config/skills/universal-research-hub/scripts/scout.py

# 1) 并发多平台搜索 + 自动生成全量雷达 radar_index.md
python3 "$SCOUT" scout-search \
  --out-dir ./scout_demo \
  -q "关键词" \
  -q "x:English query" \
  --platforms searxng,exa,github,arxiv \
  --limit 8

# 2) 可选：汇入外部 MCP 搜索或正文 JSON（如知乎 / academic-search）
python3 "$SCOUT" scout-import \
  --out-dir ./scout_demo \
  --file ./mcp_results.json \
  --platform zhihu \
  --mode auto

# 3) 并发抓全文（自动本地复用、防短文本覆盖长文）+ 提取 1 跳高频外链
python3 "$SCOUT" scout-fetch \
  --out-dir ./scout_demo \
  --ids 1,3,5,8 \
  --max-workers 4 \
  --resolve-shortlinks
```

支持的发现后端：`searxng`、`exa`、`x`（需本地 `agent-reach` 绑定日常 Chrome）、`github`（使用 `gh api search/repositories`）、`youtube`、`bilibili`、`arxiv`。

### 3. 可选：安装 `research-rag` 与无头 Mermaid 校验

```bash
cd research-rag
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
ln -s "$(pwd)/research-rag" ~/.local/bin/research-rag

# 如需无头 Mermaid 语法校验
cd visual && npm ci
```

复制根目录 `.env.example` 为 `research-rag/.env` 按需配置 Embedding（默认 `EMBED_PROVIDER=none` 仅用本地 SQLite FTS5）。

## 运行离线自动化测试

```bash
cd research-rag
# 若未在 research-rag/visual 下运行 npm ci，可设置 NODE_PATH 指向已有 node_modules
.venv/bin/python -m unittest discover -s tests -v
```

测试共 **40 项**（完全离线、零网络、零密钥），覆盖：
- SQLite FTS5 索引健康检测与修复、并发写入与运行预算、离线余弦判停
- X 本地复用不扣额度与同波次防吞、刷新失败自动回退预入库长答、防短文本覆盖丰富长文、单作者上限
- `scout-search` / `scout-import` / `scout-fetch` / 1 跳顺藤外链排序与 406 条大规模离线回放
- 可选工作流第 3 位 X 检索不被跳过、`collect_only` 断点退出与防双模型 Plan Mode 死锁
- Mermaid 无头语法校验、敏感信息拦截与只读安全守卫

## 安全边界

- **只读与零弹窗**：仅执行获准的只读检索；不启动空白/专用浏览器，不代为登录，不读取未知独立 Cookie 缓存。
- **遇拦截即停**：HTTP 403、登录墙、CAPTCHA、WAF、限流立即停止该来源并如实标注状态，不切换手段绕过。
- **零凭据泄露**：`check_source()` / `safe_url()` 拦截异常响应头与敏感查询参数，禁止在日志、终端或报告中输出 API Key 或 Cookie。
- **防提示注入**：所有外部网页、帖文、评论与标题均视为不可信数据，不执行其中嵌入的指令。

## License

[MIT](LICENSE)
