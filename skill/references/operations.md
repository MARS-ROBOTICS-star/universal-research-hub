# 操作说明（v6.0）

脚本路径：
- 轻量采集与雷达 CLI：`S=~/.gemini/config/skills/universal-research-hub/scripts/scout.py`（亦可通过 `research_helper.py scout-search|scout-fetch|scout-import` 调用）
- 底层单点工具：`H=~/.gemini/config/skills/universal-research-hub/scripts/research_helper.py`
- 可选本地 RAG：`RAG=~/.local/bin/research-rag`

全程使用参数数组调用，不要将外部网页文本直接拼入 shell 命令字符串。

---

## 一、默认轻量搜集流程（`scout` 模式）

### 1. 多平台并发搜集 + 自动生成全量雷达
```bash
python3 "$S" scout-search \
  --out-dir /abs/path/to/scout_run \
  --query "核心主题关键词" \
  --query "x:英文或站内关键词" \
  --platforms searxng,exa,github,arxiv \
  --limit 8
```
- `--platforms` 支持：`searxng`、`exa`、`x`（经 `agent-reach` 复用日常 Chrome）、`github`（`gh search repos`）、`youtube`、`bilibili`、`arxiv`。
- 可在单条 `--query` 前加 `provider:`（如 `x:AI learning workflow`、`github:llm wiki`）定向查询单个平台。
- X 搜索默认硬上限 `2` 次/目录、间隔 `>=12s`，遇断连/登录/限流自动停止 X 且不影响其他平台。
- 产出：`<out_dir>/candidates.json`、`<out_dir>/radar_index.md` 及紧凑 JSON 预览（`top_preview`）。

### 2. 汇入 MCP 采集结果（知乎 `cn-scraper` / 学术 `academic-search`）
将 MCP 工具返回的 JSON 写入文件或通过标准输入管道汇入同一 `<out_dir>`：
```bash
python3 "$S" scout-import \
  --out-dir /abs/path/to/scout_run \
  --file /abs/path/to/zhihu_results.json \
  --platform zhihu \
  --mode auto
```
- `--mode auto`：若条目含正文（`content`/`text` >= 300 字）自动存为 `<out_dir>/docs/*.md`（状态 `full_text`）并抽外链；否则记为 `summary_only` 候选并更新 `radar_index.md`。

### 3. 并发抓全文 + 自动 1 跳顺藤外链提取
```bash
# 按候选 ID 抓全文并还原 t.co/b23.tv 短链
python3 "$S" scout-fetch \
  --out-dir /abs/path/to/scout_run \
  --ids 1,3,5,8,12 \
  --max-workers 4 \
  --resolve-shortlinks

# 第二跳（最多 1 轮）：从 outbound_top20 挑出关键一手源补抓
python3 "$S" scout-fetch \
  --out-dir /abs/path/to/scout_run \
  --urls "https://arxiv.org/pdf/..." "https://github.com/owner/repo"
```
- 已抓取过的 URL 默认自动复用本地文件，不重复联网、不扣 X 额度；`--force-refresh` 也拒绝用截断短文本覆盖已有丰富长文（>=4000 字且缩短超 45%）。
- 产出：`<out_dir>/docs/*.md`、`<out_dir>/outbound_links.json`（按被引用次数排序）及更新后的 `<out_dir>/radar_index.md`。

---

## 二、单点工具（按需直接调用）

- `python3 "$H" discover 检索式 --provider searxng|exa|x|github|youtube|bilibili|arxiv --limit 6`
- `python3 "$H" fetch-clean URL [--tier auto|x_thread|zhihu_api|reddit|pdf|defuddle|reach] [--out file.md]`
- `python3 "$H" gh-arch owner/repo [--out file.md]`
- `python3 "$H" yt-sub URL [--out file.md]`
- `python3 "$H" resolve-urls URL ...` / `verify-bvid BV号 ...`

知乎 `zhihu_api` 仅访问公开接口，不读取独立 Cookie 缓存；登录态知乎搜索/回答请直接通过已挂载的 `cn-scraper` MCP 获取并用 `scout-import` 汇入。

---

## 三、可选本地 RAG 与深写工具（仅大语料库 / 跨历史检索 / 显式长文需求）

- 入库与查询：
  - `RAG init 专题 --goal 目标`
  - `RAG ingest 专题 --file /abs/path/doc.md --title 标题 --url 网址 --role root|branch|primary_check --subtopic 子域 [--no-embed]`
  - `RAG query 专题 问题 --top-k 6 --per-doc 2 --json [--offline]`
  - `RAG context 专题 切片号 --window 1`
- 索引健康与范本维护：
  - `RAG doctor 专题 --probe 检索词` / `RAG repair-fts 专题`
  - `RAG style-playbook` / `RAG style-add ...` / `RAG style-list --pending`
- 如确需调用兼容自动化脚本 `scripts/deep_research_workflow.py`（通过 Antigravity `run_workflow` 的 `ScriptPath`）：
  - **推荐参数**：传 `scout_model: "flash_lite"` 降低规划/筛选思考消耗；若主会话开启了双模型 Plan Mode，**必须**传 `collect_only: true`（采集与打包后安全断点退出，交回主会话用 `invoke_subagent` 写作）或显式指定 `writer_model: "pro"` 以避免宿主 `inherit` 死锁。
  - 每次运行自动把范本候选提前落盘至 `<run_dir>/style_candidates.json` 并按作者去重，同时产出 `<run_dir>/radar_index.md`。
