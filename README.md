# 标题相似度检测与聚类

> 当前状态：V2 已发布为在线默认模型。Flask 加载 models/v2，models/v1 保留用于回滚和对照。

本项目是智能系统开发综合训练课程设计，题目为“标题相似度检测与聚类”（工程设计 G）。系统对真实中文学位论文题名进行规范化、分词、词级 TF-IDF、余弦相似度、编辑距离、字符二元组 Jaccard 和无监督 K-means 聚类，并提供 Flask + ECharts 交互演示。

## V1 与 V2

- **V1 基线**：497 条 OpenAlex 题名，词级 TF-IDF 2114 维，K=7，轮廓系数约 0.0070；保存于 models/v1，继续支持回滚。
- **V2 在线默认**：扩展为 977 条题名，其中 OpenAlex 497 条、NDLTD 480 条；OpenCC 繁转简后拟合 4069 维词级 TF-IDF，K=8，轮廓系数 0.004754。
- **V2 的理由**：扩大来源与学科覆盖，统一繁简预处理，采用五种随机种子的聚类复核协议，并把 Jaccard 作为第三种连续分数。
- **V2 的边界**：最大簇 678 条，占约 69.4%，聚类边界仍弱；V2 是范围和工程口径的升级，不宣称语义聚类质量已根本提高。

## 快速运行

在工作区根目录执行：

    python -m pip install -r requirements-dev.txt
    python app.py

浏览器打开 http://127.0.0.1:5000 。仓库已包含 models/v2、models/v1、原始数据、模型结果与说明书，直接运行 app.py 即可演示。

本次实测 V2 模型加载约 1.5 秒；首次请求会初始化 jieba 词典，之后双题比较通常为毫秒级。默认模型由环境变量 TITLE_SIM_MODEL 控制，例如需要回滚到 V1 时在 PowerShell 中先执行：

    $env:TITLE_SIM_MODEL = "v1"
    python app.py

## V2 页面功能

- **双题比较**：显示余弦、编辑相似度、Jaccard、编辑距离、等级提示、有效词与去停用词。
- **相似检索**：返回 Top-K 相近标题、三种分数、来源年份与最接近的 V2 簇。
- **聚类图谱**：ECharts 展示 977 条标题的二维 SVD 投影、8 个簇的规模与高权重词。
- **繁简一致**：在线 V2 对输入和候选统一执行 OpenCC t2s，繁体标题与对应简体标题可得到一致的三种分数。
- **状态提示**：余弦不可用时给出说明并按编辑相似度检索；零向量不分配簇。

页面截图在 reports/screenshots/，均已在真实 Chrome 中按 V2 重新采集；ui_check.json 记录 977 条、8 个簇与无浏览器错误。

## 数据来源

OpenAlex 元数据采用 CC0。V1 从 2762 条候选记录中筛选出 497 条真实中文标题：限定机构知识库来源，要求至少 6 个汉字，规范化后去重；排除非机构来源 102 条、汉字不足 2162 条、重复 1 条。基线覆盖 2010～2024 年，年份只是发表时间，不等同学生年级。

NDLTD 补充样本来自国家图书馆公开书目，按政府资料开放授权条款使用。按 105、109、112 三个毕业学年度，在工程、教育、法律、商科、健康、农业、艺术、计算机八个方向各抽 20 条，单校最多 20 条，最终 480 条来自 92 所学校。原始繁体题名、学校、系所、学年度、学位和链接保存在 data/raw/ndltd_sample.csv，原始快照保留作者等个人信息不进入模型。

详细字段、抽样规则、来源地址与 SHA-256 见 [数据说明](data/README.md)。

## V2 模型

- **语料**：977 条，OpenAlex 497 条与 NDLTD 480 条；V2 内部编号沿用 T0001…T0497 并新增 N0001…N0480。
- **规范化**：OpenCC t2s 统一繁简，保留原始题名用于展示；NFKC、大小写折叠与字母数字规范化用于字符度量。
- **词级表示**：jieba 分词，去除 814 个停用词与噪声，得到 977×4069 稀疏矩阵，7468 个非零项，密度约 0.188%。
- **聚类**：词级 TF-IDF 上拟合 K-means，K=8、seed=42、n_init=20；轮廓系数 0.004754，惯性 954.017984，五种子平均 ARI 0.346。
- **簇规模**：678、44、82、37、54、29、24、29；实际最小簇 24 条，最大簇 678 条。
- **阈值**：按 V2 自身 476776 对重新计算；余弦 P99/P97.5 为 0.095580/0.046871，编辑相似度 P99/P97.5 为 0.166667/0.133333。
- **产物**：models/v2 包含 vectorizer.joblib、kmeans.joblib、title_matrix.npz、stopwords.json、titles.csv、cluster_coordinates.csv、metadata.json。
- **血缘**：metadata 记录 OpenCC 版本、繁简规则、五种随机种子、候选指标、阈值、数据来源和构建时间。

V2 在 476776 对上的余弦均值为 0.002720、最大 0.703664，462446 对为零；编辑相似度均值 0.028571、最大 0.909091，263875 对为零；编辑距离中位数 25。统计保存在 data/results/v2/model_summary.json，Top20 名单也在同目录。

## 表示方案对照

每套语料对同一批题名分别拟合词级和字符级 TF-IDF。字符级取连续 2～3 字符片段；两者均作 L2 归一化。每个 K 用种子 42、7、19、73、109，每种子 n_init=20。候选须满足最小簇不低于 max(8, 向上取整 2% 样本数) 且最大簇不超过 75%，再优先选轮廓系数最高者，并报告 CH、DB 与跨种子 ARI。

- **原始词级**：K=8，轮廓系数 0.00861，最大簇 66.4%，平均 ARI 0.465。
- **原始字符级**：K=7，轮廓系数 0.00614，最大簇 30.6%，平均 ARI 0.309。
- **扩展词级**：K=8，轮廓系数 0.00475，最大簇 69.4%，平均 ARI 0.346；封装为 V2。
- **扩展字符级**：K=9，轮廓系数 0.00395，最大簇 31.3%，平均 ARI 0.221。

字符级能分散最大簇，但轮廓系数、稳定性和 DB 都更差，且更容易受“之研究”、年份或来源措辞影响，因此没有成为在线主模型。完整证据见 [扩展实验报告](reports/extension_results.md)。

## 三种相似度

余弦相似度比较 L2 归一化 TF-IDF 向量的方向，擅长发现共享专业词。编辑距离用 RapidFuzz 精确计算字符级 Levenshtein 距离，并以 1 减距离除以最长标题长度转为相似度。Jaccard 取相邻两字符的集合，以交集大小除以并集大小，补充局部片段重合的视角。

原始 V1 语料的分层审阅显示，余弦、编辑与 Jaccard 的 P99 高分样本仍可能只是共享年份、地名或套语。当前页面使用“高分区／较高分区”措辞，不把它写成有监督预测准确率。审阅只有 61 组且为单审阅者结果，只用于误差分析，不用于训练分类器。

## 性能优化

V1 基准只比较两两打分阶段，数据读取、预处理与一次共同 TF-IDF 拟合不计入。基线是易读的 Python 标量循环；优化版用稀疏矩阵乘法与 RapidFuzz 位并行编辑距离。

| 阶段 | 基线/ms | 优化/ms | 加速 |
| --- | ---: | ---: | ---: |
| 余弦矩阵 | 31,990.9 | 2.1 | 15,234× |
| 编辑距离 | 8,007.0 | 94.3 | 84.9× |
| 合计 | 39,997.8 | 95.9 | 417× |

基线运行 1 次，优化版 5 次取中位数。余弦最大绝对差约 2.22×10⁻¹⁶，编辑距离 123256 对完全一致。V2 沿用相同实现；打包实测 476776 对的余弦矩阵约 7 毫秒、编辑距离约 368 毫秒，正式基准结论仍引用可重复的 V1 数据。

## 后端接口

- **GET /api/health**：返回 status、model_loaded、model_version，默认为 v2。
- **GET /api/model-info**：返回版本、977 条、来源计数、4069 维、K=8、簇规模与 V2 阈值。
- **POST /api/compare**：接收 title_a、title_b，返回余弦、编辑距离、编辑相似度、Jaccard 与等级。
- **POST /api/similar**：接收 title、top_k，返回 Top-K 相似邻居、三种分数与最近簇。
- **GET /api/clusters**：返回 V2 的 8 个簇统计与 977 个二维展示点。

错误输入返回 400 和结构化错误码，每个响应带 request_id。models/v1 仍可由 create_app(model_dir=Path("models/v1")) 或环境变量加载，用于版本对照。

## 日志

运行 python app.py 后，控制台和 logs/app.log 同时输出带时间、级别、模块、请求编号与耗时的日志，文件 2 MB 轮转并保留 3 份。训练 V2 另写入 logs/train_v2.log，记录语料来源、词表、非零项、K、轮廓系数、簇规模和保存位置。默认不记录完整标题原文，异常输入记 WARNING，未处理错误记 ERROR 并保留堆栈。

## 验证与复现

    python -m pytest
    python scripts/check_ui.py

check_ui.py 需要先启动 python app.py；它用真实 Chrome 检查双题比较、相似检索、聚类视图和移动端，当前 ui_check.json 显示 V2 的 497+480=977 条、8 簇、无控制台错误、无横向溢出。自动化测试覆盖 V2 产物完整性、繁简一致、V1 回滚、三种分数、零向量与输入校验。

完整重建顺序：

    python scripts/prepare_data.py
    python scripts/train.py --version v1
    python scripts/benchmark.py --repeats 5
    python scripts/compare_clustering.py
    python scripts/audit_similarity.py
    python scripts/generate_report_assets.py --clustering-comparison
    python scripts/train_v2.py
    python scripts/generate_v2_figures.py
    python scripts/build_report.py
    python scripts/finalize_report.py

data/raw 已包含下载快照，日常重建无需再次请求 OpenAlex 或 NDLTD。train_v2.py 会检查语料确为 497+480、无空文档或零向量，并核对 K=8 的惯性与轮廓系数与已验证对照一致后才保存 models/v2。

## 项目结构

- **app.py**：本地 Flask 入口，默认加载 V2。
- **src/title_sim/**：预处理、相似度、产物加载、推理服务、日志、Flask、ECharts 前端。
- **models/v2/**：当前在线模型、977 条标题、簇坐标与版本元数据。
- **models/v1/**：497 条基线模型，保留回滚。
- **data/processed/**：OpenAlex 497 条正式基线、审计与审阅记录。
- **data/raw/**：OpenAlex 原始响应与 NDLTD 480 条公开样本。
- **data/results/**：V1 两两结果、基准、聚类对照、相似度审计。
- **data/results/v2/**：V2 分布摘要与 Top20 相似对。
- **reports/**：实验图、V2 架构/簇/阈值图、V2 页面截图、说明书预览。
- **scripts/**：下载、抽样、训练、基准、对照、审计、图表和报告生成。
- **tests/**：核心算法、产物与 API 测试。
- **config/**：通用与领域停用词及来源说明。

## 说明书

正式说明书 [230103501041王顺--智能系统开发综合训练--说明书.docx](230103501041王顺--智能系统开发综合训练--说明书.docx) 与 [PDF 预览](reports/说明书预览.pdf) 已按 V2 更新：最终版共 28 页，含 10 张实际图、7 张表和 13 篇参考文献。语料概况、三种相似度分布、方法联合分布、K 值诊断与投影均使用 V2 的 977 条语料和 476776 对结果；性能对比图明确标为 V1 基线算法优化基准，高分区间审阅图明确标为原始语料人工复核。展示公式含 TF-IDF、余弦、编辑相似度与 K-means 目标函数，全部由 LaTeX 源转换为 Word 原生 OMML 公式，可在 Word 中编辑。

reports/experiment_results.md 保留为 V1 基线实验素材，reports/extension_results.md 记录扩展对照与审计。最终以 README、models/*/metadata.json、Flask 实际接口和正式说明书为准。
