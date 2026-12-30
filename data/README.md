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

- 数据量低于最初约 1,000～3,000 条的目标；扩大年份和来源后，实际可用的中文标题仍只有 497 条。本项目优先保证真实性和可追溯性。
- 数据集中于机构知识库覆盖的学科，不代表全部中文论文标题总体。
- 年份是文献发表年份，无法可靠还原任务书中的学生年级。
- 模型输入与结果仅用于课程实验和演示，不能据此判断论文质量或原创性。

## 结果文件

- **data/results/pairwise_similarities.csv**：123,256 对标题的两种分数与编辑距离。
- **data/results/top20_cosine_pairs.csv**：余弦分数最高的 20 对。
- **data/results/top20_edit_pairs.csv**：编辑距离相似度最高的 20 对。
- **data/results/benchmark.json**：基线与优化版计时及一致性。
- **data/results/analysis_summary.json**：数据、相似度和聚类统计。
