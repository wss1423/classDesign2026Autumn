# 数据说明

## 来源与许可

数据来自 OpenAlex Works API 的公开学术元数据。OpenAlex 元数据采用 CC0；本项目只保存标题、年份、来源、落地页和 DOI 等公开题录字段，不请求作者姓名等个人信息。

下载条件为：类型是学位论文、语言标记 zh、来源国家/地区 CN。公开数据存在字段误差，尤其是语言标记与实际标题不一致，因此原始记录只作为候选池，不能直接全部用于中文标题实验。

## 原始快照

- **扩展原始池**：data/raw/openalex_dissertations_zh_2010_2025.json
- **初期试点**：data/raw/openalex_dissertations_zh_2014_2017.json
- **扩展查询量**：2,762 条，保存时间及筛选条件见 JSON 顶层字段。
- **下载脚本**：scripts/download_openalex.py，支持年份、分页大小和输出路径。
- **审计原则**：保留 API 原始标题与标识，清洗不覆盖原始快照。

## 正式语料

正式数据为 data/processed/titles.csv，采用 UTF-8 with BOM，便于 Excel 打开，也适合 Python 的 utf-8-sig 读取。

- **title_id**：本项目编号 T0001 起。
- **openalex_id**：OpenAlex 作品标识。
- **raw_title**：API 返回的标题原文。
- **normalized_title**：NFKC 与空白规范化后的展示标题。
- **publication_year**：公开发表年份，不等同学生年级。
- **source**：机构知识库名称。
- **landing_page_url**：来源落地页，可为空。
- **doi**：DOI，可为空。
- **normalized_key**：去空白标点、折叠大小写后的去重键。

## 筛选与审计

清洗脚本为 scripts/prepare_data.py，审计摘要为 data/processed/data_summary.json。

1. 仅保留名称属于机构知识库或机构开放仓储的条目，排除 102 条。
2. 原始标题至少含 6 个汉字，排除 2,162 条。候选池中标题汉字数呈明显断层，少于 6 个的均为英文标题或少量乱码，不含被误删的纯中文短标题。
3. 用 NFKC、大小写折叠并仅保留字母数字汉字后的键去重，排除 1 条。
4. 最终保留 497 条，年份 2010～2024，其中 2022 年没有合格标题。

机构分布：兰州大学 336 条，中科院生态环境研究中心 89 条，中科院心理研究所 55 条，其余四家机构合计 17 条。

## 使用边界

- 原始 OpenAlex 语料保留 497 条，加入 NDLTD 后扩展聚类语料为 977 条。
- 数据集中于机构知识库覆盖的学科，不代表全部中文论文标题总体。
- 年份是文献发表年份，无法可靠还原任务书中的学生年级。
- 模型输入与结果仅用于课程实验和演示，不能据此判断论文质量或原创性。

## NDLTD 扩展样本

补充样本出自国家图书馆发布的臺灣博碩士論文知識加值系統书目，仅保存题名、学校、系所、学年度、学位与论文链接。数据依政府资料开放授权条款第 1 版使用。原始题录中的作者、指导教授和外文题名未纳入快照。[数据目录](https://data.gov.tw/dataset/14024) · [授权条款](https://data.gov.tw/license)

- 按 105、109、112 三个学年度取样，约对应 2016、2020、2023 学年度的起始年。这是毕业学年度，和 OpenAlex 的发表年份字段分别保存。
- 以系所名称匹配工程、教育、法律、商科、健康、农业、艺术、计算机八个方向。只接受唯一匹配，学科字段用于分层抽样，不作为聚类真值。
- 每个学科与学年度组合保留 20 条。按固定种子和记录 URL 的 SHA-256 值排列候选，每所学校最多保留 20 条。用 OpenCC `t2s` 和原实验的标题规范化规则去重，并与原语料交叉去重。
- 共 480 条、92 所学校，含硕士论文 452 条和博士论文 28 条。仓库快照保留原始繁体题名，扩展实验在建模时统一转换字形。
- 重新获取可运行 `python scripts/sample_ndltd.py`。指定 `--input-dir` 可读取本地原始 CSV。源文件的下载地址、SHA-256、过滤计数和抽样规则见 [快照清单](raw/ndltd_sample.json)。不同时间下载的上游文件可能更新，默认复现直接读取 [仓库快照](raw/ndltd_sample.csv)。

## 结果文件

- **data/results/pairwise_similarities.csv**：123,256 对标题的两种分数与编辑距离。
- **data/results/top20_cosine_pairs.csv**：余弦分数最高的 20 对。
- **data/results/top20_edit_pairs.csv**：编辑距离相似度最高的 20 对。
- **data/results/benchmark.json**：基线与优化版计时及一致性。
- **data/results/analysis_summary.json**：数据、相似度和聚类统计。
- **data/results/clustering_comparison.json** 记录 K 扫描、稳定性、簇大小和代表题名编号。
- **data/results/clustering_assignments.csv** 记录两个语料下的逐条归属，两种表示各有一列。
- **data/processed/title_pair_review.csv** 记录 61 对题名的单次审阅标签及理由，编号可回查原始语料。
- **data/results/similarity_audit.json** 记录分档审阅、长度基准和三种分数的分布统计。

## V2 正式模型数据

V2 在线模型由 scripts/train_v2.py 从 OpenAlex 497 条与 NDLTD 480 条原始题名组装，共 977 条。建模时对两边都执行 OpenCC t2s；输出 models/v2/titles.csv 保留原始题名 raw_title，同时保存规范化题名、来源 provider、学校或机构、学科、年份或学年度及簇标签。V2 内 OpenAlex 编号为 T0001…T0497，NDLTD 为 N0001…N0480。

- **models/v2/metadata.json**：版本 v2、来源计数、OpenCC 口径、4069 维 TF-IDF、K=8、五种子稳定性、V2 阈值与数据血缘。
- **data/results/v2/model_summary.json**：476776 对题名的余弦、编辑距离与编辑相似度分布。
- **data/results/v2/top20_cosine_pairs.csv** 与 **top20_edit_pairs.csv**：V2 语料中的高分代表对。

V1 的 models/v1 及 data/results 下原始结果继续保留，用于回滚和版本对照。
