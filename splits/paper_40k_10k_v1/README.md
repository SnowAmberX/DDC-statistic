# Frozen DDC Paper Split (`paper_40k_10k_v1`)

本目录定义并冻结 DDC 文本分类论文实验数据集（`ddc-paper-40k-10k-v1`），基于上游 [cleaned_v3_1 清洗语料](../../data/cleaned_v3_1/manifest.json)（commit `6cef354177e824f541bff2437f3119cd5bc07387`）进行确定性、字节级可复现构建。

## 1. 分区总览

| 分区 / 指标 | 数量 | 覆盖三位类 | 说明 |
| --- | ---: | ---: | --- |
| 训练集 ([train.csv](../../data/paper_40k_10k_v1/train.csv)) | **40,000** | 899 | 39,999 条 `other` + 1 条人工审阅通过的 `DDC 500` AG News（其中 6 类仅在训练中出现） |
| 独立验证集 ([val.csv](../../data/paper_40k_10k_v1/val.csv)) | **3,000** | 829 | 0 条 AG News，与 `train`/`test` 作品簇完全互斥，供全模型统一早停、超参与 Prompt 选择 |
| 共同测试集 ([test.csv](../../data/paper_40k_10k_v1/test.csv)) | **10,000** | 893 | 0 条 AG News，含 **9,686** 条 In-Source 与 **314** 条（103 类）双向纯谱系 Cross-Source OOD |
| 馆藏核验专项集 ([catalogue_verified.csv](../../data/cleaned_v3_1/catalogue_verified.csv)) | **26** | — | 独立保留的馆藏核验图书，与三分区零重叠 |
| 金标核验扩充队列 ([gold_audit_candidates.csv](../../data/paper_40k_10k_v1/gold_audit_candidates.csv)) | **400** | — | 从 `test.csv` 按长尾/中部过采样抽取，附带精确 `sampling_weight` (`N / n`) 供馆藏/双人盲审 |

> 分类模型训练与评测仅应输入 `Title` 与 `abstract` 两列；`DDC` 必须按字符串读取以保留前导零。

---

## 2. 数据预处理策略 (`preprocess.py`)

在 [cleaned_v3_1](../../cleaning/README.md) 行级清洗基础上，切分前执行确定性、可逐行回放的二次文本预处理与质量筛查（源码见 [preprocess.py](preprocess.py)）：

1. **句末标点无空格粘连修复（`repair_glued_text`）**
   - **修复规则**：对 `Title` 与 `abstract` 中句末标点 `[.!?]` 紧接大写字母词（含两字母词如 `He`/`It`/`To`/`In` 及独立 `I`）以及闭合引号/括号后的粘连（如 `changes."This`）自动补 1 个空格。
   - **保护名单**：跳过 URL、邮箱、域名（含 `.com/.org/.net/.edu/.gov/.cloud/...`）、多点技术标识符（如 `System.Threading.Tasks`）、常见缩写（`e.g.`、`i.e.`、`Ph.D.`、`U.S.` 等）以及非标准句首词的 `TitleCase.Brand` 品牌名（如 `Bright.Bazaar`、`Hello!Lucky`）。
   - **审计追踪**：本次发布共有 **2,278** 条入选作品完成标点空格修复，在 `assignments.csv` 标记 `text_repaired=1`，并由 `verify.py` 与上游原文逐行比对校验。
2. **作者简介识别与分级处置（`is_author_bio` / `has_mixed_author_bio`）**
   - **纯作者履历（`author_bio`）**：要求不含图书内容叙述词，且强履历句占比 `≥ 60%`（或以 `About the Author` 开头且满足履历占比/短文条件），避免误杀末尾附带 1–2 句作者介绍的长篇书籍简介。全池排除 **10** 条纯作者履历记录（`val`/`test` 门禁要求 0 条命中）。
   - **混合型作者简介（`mixed_author_bio`）**：对正文后段出现 `About the author:` 的记录单独打标，不删除训练样本，但在 `val`/`test` 抽样时优先避开。
3. **截断文本与超长粘连词准入控制（`inspect_quality`）**
   - 检测末尾省略号截断（`trailing_ellipsis`：`...` / `…` 结尾）、硬截断（`hard_truncation`：无句末标点且长度位于 585–605 字符，或以逗号/悬空介词冠词连词结尾如 `for`/`of`/`the`）以及超长粘连词（`glued_long_token`）。
   - `val.csv` 与 `test.csv` 抽样时**优先使用无质量标记样本**；仅当极稀疏类无干净候选可替时允许回退，并在 `assignments.csv` 显式标记 `quality_exception=1`（本版 `val` 为 **0** 条、`test` 为 **1** 条、`train` 为 **269** 条）。

---

## 3. 切分与防泄露策略 (`families.py` + `build.py`)

### 3.1 作品簇（`family_id`）原子化切分与防泄露口径
切分前对全部 `other` 候选作品、1 条审阅通过的 `DDC 500` AG News 作品及 26 条馆藏核验锚点执行联合聚类（源码见 [families.py](families.py) 与 [near_match.cpp](near_match.cpp)）：
- **平衡括号丛书/版次/卷号剥离（`series_suffix`）**：仅剥离平衡匹配的尾随 `(...)`、`[...]`、`（...）`、`【...】`（支持嵌套括号，拒绝错配括号）以及括号外的版次/卷号后缀（如 `, 58th Edition`、`Vol. 2`）。
- **主标题与副标题变体对齐（`principal_title`）**：切分 `:` / `：` / `;` / ` - ` / `/` 前的主标题并统一去除前导冠词（`The/A/An`）。对**一方为裸主标题、另一方带副标题**的候选对，在满足摘要重叠（词级 Jaccard `≥ 0.15` 或连续共享 `≥ 8` 词）或主标题满足 `≥ 3` 词 `≥ 14` 字符（或 2 词长专名 `≥ 16` 字符，不限同 DDC）时并簇；对**双方均带不同副标题**的同系列不同卷（如 *Daily Study Bible* 不同分卷），仅在强摘要重叠（Jaccard `≥ 0.35` 或连续共享 `≥ 15` 词）时并簇。
- **去套话后的三档 n-gram 近重复检测（`near_match.cpp`）**：
  - 匹配前基于 110k 全语料识别出现 `≥ 12` 次的长句（`≥ 8` 词）作为出版社/丛书套话并剥离，防止 Penguin Classics / Fodor's / Zondervan 等通用文案经并查集传递误合并不同作品。
  - **Tier A（`near_4gram_60`）**：共享 `≥ 8` 个不同 4-gram 且覆盖较短摘要 `≥ 60%`；
  - **Tier B（`near_3gram_50`）**：共享 `≥ 15` 个不同 3-gram 且覆盖较短摘要 `≥ 50%`（跨 DDC 时基于完整规范化题名要求词重叠 `≥ 50%`，既防模板误链又保留括号内主题词如 *Minecraft*）；
  - **Tier C（`shared_passage_8gram`）**：共享 `≥ 15` 个不同 8-gram（不要求全部连续，不限总长比例）。
- **隔离结果**：共识别 **1,660** 个多成员作品簇（`family_audit.csv` 全量记录互斥并簇原因组合）；**656** 个跨 DDC 作品簇与 **2** 条与 26 本馆藏锚点关联的作品被隔离不入集。每个 `family_id` 整体归属单一分区，且 `val`/`test` 每个 `family_id` 至多抽取 1 条代表作品。

### 3.2 降低并量化批次捷径：去除同源配平 + 双向全谱系跨源 OOD 切片
- **取消 `source_file` 正向配平**：`draw_families()` 仅按**摘要词数四分位（`abstract_length_band`）+ 基于 `family_id` 的确定性 SHA-256 哈希**分层等距抽样。因上游语料本身存在按 DDC 区间分文件采集的结构，去除配平不能从根本上消除 in-source 切片的同源占比，而是通过独立 OOD 切片显式隔离与量化批次捷径。
- **双向全谱系 OOD 留出（`select_ood_sources`）**：
  - 读取 `cleaned_v3_1/group_members.csv.gz` 中每条作品的全部 `eligible` 上游成员源文件；
  - 全局留出文件 `book_descriptions_all2.csv` 以及各类按容量安全选出的类级 OOD 源文件，实施**双向全谱系隔离**：不仅禁止其成员进入 `train`/`val`，且入选 OOD 测试切片的作品其全部上游 `eligible` 源文件必须完全属于该类的 OOD 源文件集合（混合谱系作品簇共 **6,547** 个整体留置不入集）；
  - 最终 10,000 条共同测试集划分为 **9,686** 条 In-Source 测试样本与 **314** 条（覆盖 **103** 类）严格双向纯谱系 Cross-Source OOD 测试样本。
- **评测建议**：论文评测时建议同时报告 **Overall / In-Source / Cross-Source (OOD)**、按来源文件分层的 OOD 指标以及仅用摘要的消融实验。

### 3.3 三分区配额、长尾再平衡与金标核验队列
- **测试集（10,000 条，893 类）**：以 [approved_quotas.csv](approved_quotas.csv) 为基线，对测试配额 `1–5` 条且总可用作品簇 `≥ 20`（非 OOD 簇 `≥ 14`）的中尾类将测试下限抬升至 `6` 条，并从头部最高配额类（15–16 下调至 14–15）确定性微调保持总量精确为 `10,000`。分桶分布：`head_10_plus` 612 类、`mid_4_9` 97 类、`tail_1_3` 184 类（含 87 个单样本类）。评测应固定报告分桶 Macro-F1、Bootstrap 95% 置信区间与 DDC 1/2/3 级层级 F1。
- **独立验证集（3,000 条，829 类）**：从 `test` 抽取后的非 OOD 剩余作品簇抽取固定 3,000 条；早停与超参选择建议使用 Micro-F1 或层级 F1。
- **训练集（40,000 条，899 类）**：从剩余非 OOD 作品簇按“最小类优先注水填充 + 确定性类哈希”抽满 39,999 条，加上 1 条人工审阅通过的 `DDC 500` AG News 作品（审阅规则与 28 条裁决见 [ag_review.py](ag_review.py) 与 [ag500_decisions.csv](ag500_decisions.csv)）。
- **金标核验扩充队列（400 条）**：对长尾与中部实施保底过采样（`tail_1_3`: 28 非 OOD + 7 OOD；`mid_4_9`: 42 非 OOD + 17 OOD；`head_10_plus`: 296 非 OOD + 10 OOD），附带精确 `sampling_weight` (`N / n`) 供分层加权误差估计；人工核验时建议先隐去 `upstream_DDC` 盲审再解盲。

---

## 4. 冻结与不可变性策略

为确保所有模型与后续论文实验在完全一致的数据字节上复现与对比，本发布实施五重冻结保障：

1. **上游与代码输入全链路 SHA-256 锁定**：[manifest.json](../../data/paper_40k_10k_v1/manifest.json) 同时锁定上游 `cleaned_v3_1` Git commit（`6cef3541...`）、清洗清单与 5 张上游核心表解码后 SHA-256、本目录全部 7 个构建输入文件（`build.py`、`families.py`、`preprocess.py`、`near_match.cpp`、`approved_quotas.csv`、`ag500_decisions.csv`、`ag_review.py`）的 SHA-256，以及全部 8 个输出 CSV 的 SHA-256。
2. **清单钉值校验（`manifest.sha256`）**：[manifest.sha256](manifest.sha256) 固定 `data/paper_40k_10k_v1/manifest.json` 的摘要；`verify.py` 首步即校验该钉值，任何输入或产物改动都会立即报错阻断。
3. **不可变目录保护**：`build.py` 强制要求输出路径为全新目录，若目标目录已存在则抛出 `FileExistsError`，防止误覆盖已冻结发布包；构建过程在同级临时目录原子完成后再 `os.rename` 落盘。
4. **跨平台字节级锁定（`.gitattributes`）**：仓库 [.gitattributes](../../.gitattributes) 对 `splits/paper_40k_10k_v1/*.{py,cpp,sha256}` 与 `data/paper_40k_10k_v1/*.json` 固定 LF 换行，对 `data/paper_40k_10k_v1/*.csv` 禁用文本转换（`-text`），保证 Linux/macOS/Windows 检出字节完全一致。
5. **自动化语义门禁（`verify.py`）**：除哈希校验外，每次验收都会逐行回放验证：文本预处理前后一致性、全量 `assignments.csv` / `per_class.csv` / `gold_audit_candidates.csv` / `family_audit.csv` 语义对账、双向全谱系 OOD 零重叠、无 `author_bio` 流入验证/测试、以及跨分区主标题/冠词与三档 C++17 n-gram 零泄露。

---

## 5. 产出文件说明 (`data/paper_40k_10k_v1/`)

| 文件 | 用途 |
| --- | --- |
| `train.csv` / `val.csv` / `test.csv` | 40,000 训练 / 3,000 独立验证 / 10,000 共同测试作品（6 列标准格式） |
| `assignments.csv` | 全量 53,000 条入选作品的分区、`family_id`、`selection_stage`、`ood_source`、`text_repaired`、`quality_flags` 与 `quality_exception` 账本 |
| `per_class.csv` | 000–999 全部 1,000 个三位类的 train/val/test/test_ood/test_in_source 计数与 `tail_bucket` 分桶 |
| `family_audit.csv` | 全量 1,660 个多成员作品簇及互斥并簇原因组合 |
| `gold_audit_candidates.csv` | 400 条分层过采样（含精确 `sampling_weight`）的测试集金标扩充核验队列 |
| `ag500_review.csv` | DDC 500 候选 AG News 28 条定向审阅明细 |
| `manifest.json` | 上游 commit、输入代码/参考表、输出文件 SHA-256 及预处理与隔离统计 |

---

## 6. 复现与全量验收命令

在 `DDC-statistic` 仓库根目录运行（需 Python 3.12+ 与 C++17 编译器，默认 `c++`，可通过 `CXX` 指定）：

```sh
# 1. 验证已冻结发布包（含 manifest.sha256、逐行预处理复核、双向全谱系 OOD、主标题/三档 n-gram 泄露与账本语义门禁）
python3 splits/paper_40k_10k_v1/verify.py

# 2. 从零离线重建并做字节级一致对比
python3 splits/paper_40k_10k_v1/build.py --output /tmp/ddc-paper-rebuilt-v1
diff -qr data/paper_40k_10k_v1 /tmp/ddc-paper-rebuilt-v1
python3 splits/paper_40k_10k_v1/verify.py --release /tmp/ddc-paper-rebuilt-v1
rm -rf /tmp/ddc-paper-rebuilt-v1

# 3. 运行全部 16 项单元测试，或运行单个指定测试
python3 -m unittest discover -s splits/paper_40k_10k_v1 -v
python3 -m unittest discover -s splits/paper_40k_10k_v1 -k test_cross_ddc_bare_title_and_minecraft_tier_b_regressions
```

预期验收输出：
```text
Verified 40,000 training works, 3,000 validation works, 10,000 common test works, 26 reserved catalogue works, and 400 gold-audit candidates.
```
`diff -qr` 应返回空输出（字节级完全一致）。
