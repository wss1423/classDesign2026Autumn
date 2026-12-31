"""Build the official course-design report from the school DOCX template.

The output is polished afterwards by Word automation (TOC/page fields and PDF).
Baseline and extension results come from saved experiment artifacts.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import zipfile
from copy import deepcopy
from pathlib import Path

from lxml import etree
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "学号姓名--智能系统开发综合训练--说明书.docx"
OUTPUT = ROOT / "230103501041王顺--智能系统开发综合训练--说明书.docx"
FIG = ROOT / "reports" / "figures"
SHOTS = ROOT / "reports" / "screenshots"
RESULTS = ROOT / "data" / "results"
COMPARISON = json.loads((RESULTS / "clustering_comparison.json").read_text(encoding="utf-8"))
AUDIT = json.loads((RESULTS / "similarity_audit.json").read_text(encoding="utf-8"))
NDLTD = json.loads((ROOT / "data/raw/ndltd_sample.json").read_text(encoding="utf-8"))
V2 = json.loads((ROOT / "models/v2/metadata.json").read_text(encoding="utf-8"))
V2_SUMMARY = json.loads((ROOT / "data/results/v2/model_summary.json").read_text(encoding="utf-8"))
V2_PLOT = json.loads((ROOT / "data/results/v2/plot_summary.json").read_text(encoding="utf-8"))


def set_font(run, east="宋体", ascii_font="Times New Roman", size=12, bold=False, italic=False):
    run.font.name = ascii_font
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), east)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


doc = Document(TEMPLATE)
body = doc.element.body
original_paras = list(doc.paragraphs)
marker_elements = [original_paras[i]._p for i in (20, 42, 47, 51, 61, 73, 91, 100, 105, 111)]
markers = [original_paras[i] for i in (20, 42, 47, 51, 61, 73, 91, 100, 105, 111)]
template_table = doc.tables[0]

# Keep the generated contents compact enough for the template's single TOC section.
for style_name, before in (("toc 1", 2), ("toc 2", 0)):
    toc_style = doc.styles[style_name]
    toc_style.paragraph_format.line_spacing = 1.12
    toc_style.paragraph_format.space_before = Pt(before)
    toc_style.paragraph_format.space_after = Pt(0)

# Fill cover while keeping template typography and layout.
p_term = original_paras[10]
for run in list(p_term.runs):
    run._element.getparent().remove(run._element)
set_font(p_term.add_run("2026年秋季学期"), east="隶书", ascii_font="隶书", size=22)

cover_values = [
    "标题相似度检测与聚类",
    "计算机科学与技术2023级1班",
    "王顺",
    "230103501041",
    "纪东升",
    "",
]
for row, value in zip(template_table.rows, cover_values):
    cell = row.cells[1]
    paragraph = cell.paragraphs[0]
    for child in list(paragraph._p):
        if child.tag != qn("w:pPr"):
            paragraph._p.remove(child)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    if value:
        set_font(paragraph.add_run(value), east="华文中宋", ascii_font="Times New Roman", size=16)

# Keep cover paragraphs and table; keep the section-break paragraphs as boundaries.
keep = {id(template_table._tbl), *[id(el) for el in marker_elements]}
cover_ids = {id(p._p) for p in original_paras[:21]}
for child in list(body.iterchildren()):
    if child.tag == qn("w:sectPr") or id(child) in keep or id(child) in cover_ids:
        continue
    body.remove(child)

for marker in markers[1:]:
    pPr = marker._p.pPr
    for child in list(marker._p):
        if child is not pPr:
            marker._p.remove(child)
    if pPr is not None:
        for child in list(pPr):
            if child.tag != qn("w:sectPr"):
                pPr.remove(child)

# Ask Word to refresh all fields on open as an extra safety net.
settings = doc.settings.element
for old in settings.findall(qn("w:updateFields")):
    settings.remove(old)
update = OxmlElement("w:updateFields")
update.set(qn("w:val"), "true")
settings.append(update)

CURRENT = None
CITATION = re.compile(r"\[\[([0-9,\-]+)\]\]")


def locate(obj):
    if CURRENT is not None:
        element = obj._tbl if hasattr(obj, "_tbl") else obj._p
        CURRENT._p.addprevious(element)
    return obj


def rich_text(paragraph, text, size=12, east="宋体", bold=False):
    position = 0
    for match in CITATION.finditer(text):
        if match.start() > position:
            set_font(paragraph.add_run(text[position:match.start()]), east=east, size=size, bold=bold)
        cite = paragraph.add_run("[" + match.group(1) + "]")
        set_font(cite, east="宋体", size=size, bold=False)
        cite.font.superscript = True
        position = match.end()
    if position < len(text):
        set_font(paragraph.add_run(text[position:]), east=east, size=size, bold=bold)


def H1(text):
    return locate(doc.add_paragraph(text, style="Heading 1"))


def H2(text):
    return locate(doc.add_paragraph(text, style="Heading 2"))


def P(text, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=12, bold=False, before=0, after=0, line=1.36):
    paragraph = locate(doc.add_paragraph())
    paragraph.alignment = align
    fmt = paragraph.paragraph_format
    fmt.first_line_indent = Pt(size * 2) if indent else Pt(0)
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = line
    rich_text(paragraph, text, size=size, bold=bold)
    return paragraph


def latex_to_omml(latex: str):
    """Convert a LaTeX math expression to native Office Math (OMML) through pandoc."""
    with tempfile.TemporaryDirectory(prefix="title_sim_equation_") as directory:
        target = Path(directory) / "equation.docx"
        subprocess.run(
            ["pandoc", "--from=markdown", "--to=docx", "--output", str(target)],
            input="$" + latex + "$", text=True, encoding="utf-8", capture_output=True, check=True,
        )
        with zipfile.ZipFile(target) as archive:
            root = etree.fromstring(archive.read("word/document.xml"))
        math = root.find(".//{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath")
        if math is None:
            raise RuntimeError(f"Pandoc did not produce OMML for: {latex}")
        return deepcopy(math)


def FORMULA(latex, number):
    """Insert a native editable equation centered on its tab, with a right-aligned number."""
    paragraph = locate(doc.add_paragraph())
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    fmt = paragraph.paragraph_format
    fmt.first_line_indent = Pt(0)
    fmt.space_before = Pt(6)
    fmt.space_after = Pt(6)
    fmt.line_spacing = 1.0
    fmt.tab_stops.add_tab_stop(Inches(2.885), WD_TAB_ALIGNMENT.CENTER)
    fmt.tab_stops.add_tab_stop(Inches(5.77), WD_TAB_ALIGNMENT.RIGHT)
    paragraph.add_run().add_tab()
    paragraph._p.append(latex_to_omml(latex))
    paragraph.add_run().add_tab()
    set_font(paragraph.add_run(f"({number})"), size=11.5)
    return paragraph


def CAPTION(text, before=3, after=10, keep=False):
    paragraph = locate(doc.add_paragraph())
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fmt = paragraph.paragraph_format
    fmt.first_line_indent = Pt(0)
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = 1.0
    fmt.keep_with_next = keep
    set_font(paragraph.add_run(text), size=10.5)
    return paragraph


def FIGURE(path, width_in, caption):
    paragraph = locate(doc.add_paragraph())
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fmt = paragraph.paragraph_format
    fmt.first_line_indent = Pt(0)
    fmt.space_before = Pt(6)
    fmt.space_after = Pt(0)
    fmt.line_spacing = 1.0
    fmt.keep_with_next = True
    paragraph.add_run().add_picture(str(path), width=Inches(width_in))
    CAPTION(caption)


def set_cell_border(cell, edge, val="single", sz="6", color="000000"):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    element = OxmlElement("w:" + edge)
    element.set(qn("w:val"), val)
    element.set(qn("w:sz"), sz)
    element.set(qn("w:space"), "0")
    element.set(qn("w:color"), color)
    borders.append(element)


def TABLE(caption, headers, rows, widths):
    CAPTION(caption, before=8, after=5, keep=True)
    table = locate(doc.add_table(rows=1 + len(rows), cols=len(headers)))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge, val, sz in [("top", "single", "12"), ("bottom", "single", "12"), ("left", "nil", "0"), ("right", "nil", "0"), ("insideH", "nil", "0"), ("insideV", "nil", "0")]:
        item = OxmlElement("w:" + edge)
        item.set(qn("w:val"), val)
        if val != "nil":
            item.set(qn("w:sz"), sz)
            item.set(qn("w:space"), "0")
            item.set(qn("w:color"), "000000")
        borders.append(item)
    tblPr.append(borders)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    for col, width in zip(table.columns, widths):
        col.width = Inches(width)
    all_rows = [headers] + rows
    for r_index, values in enumerate(all_rows):
        row = table.rows[r_index]
        trPr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        trPr.append(cant)
        if r_index == 0:
            header = OxmlElement("w:tblHeader")
            trPr.append(header)
        for c_index, (cell, value) in enumerate(zip(row.cells, values)):
            cell.width = Inches(widths[c_index])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            fmt = paragraph.paragraph_format
            fmt.first_line_indent = Pt(0)
            fmt.space_before = Pt(3)
            fmt.space_after = Pt(3)
            fmt.line_spacing = 1.0
            fmt.keep_with_next = r_index < len(all_rows) - 1
            set_font(paragraph.add_run(str(value)), size=10.5, bold=(r_index == 0))
            if r_index == 0:
                set_cell_border(cell, "bottom", sz="6")
    spacer = locate(doc.add_paragraph())
    spacer.paragraph_format.space_after = Pt(0)
    spacer.paragraph_format.line_spacing = 1.0
    spacer.paragraph_format.space_before = Pt(0)
    set_font(spacer.add_run(""), size=4)
    return table


def END(marker):
    global CURRENT
    CURRENT = marker


# ----------------------------- 目录 -----------------------------
END(markers[1])
heading = P("目  录", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, size=16, bold=True, before=0, after=18, line=1.5)
heading.runs[0].font.name = "宋体"
heading.runs[0]._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
toc_p = locate(doc.add_paragraph())
toc_p.paragraph_format.space_before = Pt(0)
toc_p.paragraph_format.line_spacing = 1.4
run = toc_p.add_run()
begin = OxmlElement("w:fldChar")
begin.set(qn("w:fldCharType"), "begin")
begin.set(qn("w:dirty"), "true")
run._r.append(begin)
run = toc_p.add_run()
instr = OxmlElement("w:instrText")
instr.set(qn("xml:space"), "preserve")
instr.text = ' TOC \\o "1-3" \\h \\z \\u '
run._r.append(instr)
run = toc_p.add_run()
separate = OxmlElement("w:fldChar")
separate.set(qn("w:fldCharType"), "separate")
run._r.append(separate)
set_font(toc_p.add_run("目录将在打开文档时自动更新。"), size=12)
run = toc_p.add_run()
end = OxmlElement("w:fldChar")
end.set(qn("w:fldCharType"), "end")
run._r.append(end)

# ----------------------------- 摘要 -----------------------------
END(markers[2])
H1("摘  要")
abstract = (
    "本设计实现中文论文题名的相似度比较、检索与无监督聚类。在线V2模型以497条OpenAlex题名和480条国家图书馆题名为语料，"
    "经OpenCC统一字形后构建4069维词级TF-IDF，并用K-means分为8簇；轮廓系数0.0048，最大簇占69.4%。"
    "系统同时提供余弦、编辑距离和字符二元组Jaccard分数，分层审阅61组题名发现高分仍受共有年份与套语影响。"
    "字符级表示能缩小最大簇，但稳定性和分离指标下降。基线经稀疏矩阵与位并行优化，耗时由约40秒降至95.9毫秒。"
)
P(abstract, after=12)
keywords = P("", indent=False, align=WD_ALIGN_PARAGRAPH.LEFT, after=0)
set_font(keywords.add_run("关键词："), size=12, bold=True)
set_font(keywords.add_run("标题相似度、TF-IDF、Levenshtein、Jaccard、K-means"), size=12)

# ----------------------------- 前言 -----------------------------
END(markers[3])
H1("前  言")
P("自然语言处理技术使计算机能够对文本进行表示、比较与分析。随着学术文献数量持续增长，读者常需要在大量标题中快速找到主题接近的工作，或者发现同名、近义和高度相似的题名。标题虽然篇幅很短，却集中概括了研究对象、方法和问题，因此标题相似度检测既可以用于文献检索与推荐，也可以辅助发现重复选题和检查题名差异。")
P("标题相似通常有两种表现。一种是使用相同或相近的专业词，例如两条标题都包含“青藏高原”“土壤呼吸”；另一种是字面几乎相同，仅在时间、地点或个别字词上发生变化。前者适合用文本向量夹角比较，后者适合用字符串编辑成本衡量。单一指标很难同时覆盖词项差异和字符顺序差异，所以本设计同时实现余弦相似度与编辑距离相似度，并通过两两比较观察它们的一致与分歧。")
P("本课程设计完成了从数据获取到在线演示的完整流程：自行搜集并审计公开中文论文标题，使用jieba分词、停用词和TF-IDF表示文本，对全部无序标题对计算两种相似度，再用无监督K-means聚类。由于任务书未提供现成数据和待修代码，数据集来自公开学术元数据，代码以自研基线版本为诊断对象。项目最后使用Flask和ECharts展示模型推理结果，并通过日志记录离线训练与在线请求。")
P("在V1基线上补入第二套公开学位论文书目，比较词级和字符n-gram表示的聚类效果。扩展语料上的词级K=8配置已封装为models/v2并设为在线默认，字符级保留为对照；相似度分析新增Jaccard，并按统一口径审阅高分题名对。")
P("说明书共分五章。第一章说明目的与任务，第二章介绍数据与预处理，第三章给出文本表示、余弦相似度和编辑距离的原理及实验结果，第四章讨论K-means聚类过程与局限，第五章总结代码实现、优化复测和工程规范，最后给出设计总结。")

# ----------------------------- 第一章 -----------------------------
END(markers[4])
H1("一、设计目的及任务描述")
H2("1.1设计目的")
P("本设计旨在通过一个完整的小型自然语言处理任务，理解中文短文本从原始字符串到可计算向量的基本过程。通过CSV数据管理、jieba分词、停用词处理、TF-IDF向量化和两种相似度的实现，掌握文本预处理对结果的影响，并能够用数据而非主观印象评价算法。")
P("K-means部分的目的在于理解无监督学习与有监督分类的区别。聚类没有预先给定的类别标签，算法只能依据标题向量之间的空间关系划分簇，因此结果需要结合轮廓系数、簇规模和代表词进行解释。通过观察低轮廓系数等不理想结果，可以进一步认识短文本稀疏性、分词误差和评价指标对结论的约束。")
P("代码优化部分要求从可运行但低效的基线实现出发，定位重复计算和逐对循环等瓶颈，在保证结果正确的前提下改进性能，并使用统一口径复测。本设计还把模型保存为版本化产物，由后端加载并提供接口，以理解离线训练与在线推理的工程边界。")
H2("1.2设计任务与总体方案")
P("任务书要求查阅不少于5篇文献，掌握CSV创建、读取与写入，使用jieba分词并讨论分词与去停用词的必要性；了解文本向量化方法和模型，计算标题之间的余弦相似度与编辑距离相似度，使用K-means完成聚类；比较算法优劣，结合代码与结果指出问题、提出修改并优化，最后重新计算两种相似度并比较优化前后的结果和性能。")
P("围绕上述任务，方案分为离线与在线两条链路。离线完成题录获取、筛选、规范化、分词、停用词、TF-IDF、两两相似度、K-means、优化复测并保存版本化模型；在线由Flask默认加载models/v2，按同一规则预处理输入，提供双题对比、相似检索与簇归属，ECharts负责展示，models/v1继续保留用于回滚。")
P("需要说明的是，公开题录没有可信的学生年级字段，只有发表年份。因此实验保留2010～2024年的497条真实中文标题，并单独统计2014～2017年发表的233条（27028对）。报告中的年份均指发表年份，不冒充学生年级。")

# ----------------------------- 第二章 -----------------------------
END(markers[5])
H1("二、数据获取与文本预处理")
H2("2.1数据来源与审计")
P("原始数据由脚本scripts/download_openalex.py从OpenAlex Works API获取。OpenAlex是公开学术知识图谱，其元数据采用CC0许可[[10]]。查询条件为type:dissertation、language:zh、2010～2025年和来源国家/地区CN，保存时仅请求标题、年份、来源及落地页等题录字段，没有请求作者姓名或学号。试下载的2014～2017年记录单独保留为原始快照，最终实验使用扩展年份的原始池。")
P("API返回2762条候选记录，但其中大量记录的语言字段标为中文，实际标题却是英文。直接使用会把英语标题与中文标题混在同一字符和分词口径中，不符合本题对象。因此清洗脚本先限定为高校或科研机构的知识库来源，排除102条非机构来源记录；再要求原始标题至少包含6个汉字，排除2162条英文或标签异常标题；最后用Unicode NFKC、大小写折叠并仅保留字母数字汉字后的键去重，排除1条重复记录，得到497条正式语料。")
P("正式标题覆盖2010～2024年，其中2022年没有合格记录。来源以兰州大学机构知识库336条、中科院生态环境研究中心89条和中科院心理研究所55条为主，其余四家机构合计17条。样本学科和机构分布不均衡，不能代表全部中文论文标题总体。全部原始下载、筛选规则、排除数量和来源地址保存在data目录及审计摘要中，任何过滤都不覆盖原始JSON。")
P(f"为增加来源和学科覆盖，从国家图书馆的公开学位论文书目中补入{NDLTD['title_count']}条题名，覆盖{NDLTD['school_count']}所学校[[12]]。在105、109和112三个毕业学年度，分别对工程、教育、法律、商科、健康、农业、艺术与计算机每类抽取20条。单校上限20条，系所规则只用于抽样。仓库保留题名、学校、系所、学年度、学位和论文链接，并记录原始CSV地址及校验值。聚类扩展集共977条，OpenAlex发表年份与新增毕业学年度分别记录。")
FIGURE(FIG / "01_dataset_overview.png", 5.68, "图2-1  V2语料来源构成与规范化标题长度分布")
H2("2.2 CSV数据处理")
P("CSV即逗号分隔值文件，每行通常表示一条记录，以分隔符划分字段，具有纯文本、体积小和便于程序交换的优点。Python标准库csv可以逐行读取字典记录并写出文件，pandas则适合统计分析与向量化处理。本项目原始API响应保留为JSON以便追溯，清洗后的正式标题保存为data/processed/titles.csv，使用UTF-8 with BOM编码，既方便Python按utf-8-sig读取，也能用Excel直接打开而不乱码。")
P("读取时先用csv.DictReader把每行转换为以表头为键的字典，检查标题、年份与来源字段；写入时用csv.DictWriter按固定字段顺序输出，分配T0001与N0001两类稳定编号。V1产物models/v1保存497条基线结果；V2产物models/v2保存977条题名、来源、簇标签与向量，是当前在线服务直接读取的模型。data/results/pairwise_similarities.csv保留V1的123256行逐对结果，V2的476776对统计另存于data/results/v2目录。")
TABLE("表2-1  正式标题CSV的主要字段", ["字段", "含义", "示例或说明"], [
    ["title_id", "本项目编号", "T0001"],
    ["openalex_id", "公开作品标识", "W开头标识"],
    ["raw_title", "API原始标题", "保留原貌"],
    ["normalized_title", "规范化展示文本", "合并多余空白"],
    ["publication_year", "发表年份", "2014～2024"],
    ["source", "机构知识库", "来源名称"],
    ["landing_page_url", "来源页面", "可追溯地址"],
], [1.45, 1.75, 2.45])
H2("2.3标题规范化与jieba分词")
P("标题来自不同机构仓储，存在繁简、全半角、上下标、英文大小写和标点混用。OpenAlex基线先用Unicode NFKC规范化兼容字符并折叠大小写；V2扩展语料在此基础上对所有题名统一执行OpenCC繁转简，原始繁体题名仍保留在CSV中。在线V2每次查询也执行相同转换，因此繁体输入与对应简体输入可得到一致的余弦、编辑距离和Jaccard分数。为字符编辑距离准备文本时仅保留字母、数字和汉字；为TF-IDF准备文本时保留词边界，把非字母数字字符转为空格后交给jieba。")
P("中文正文没有天然空格，词才是承载语义的主要单位。jieba基于前缀词典构建有向无环图，用动态规划寻找最大概率切分路径，并对未登录的连续汉字按字频采用HMM等策略识别新词[[11]]。分词使“青藏高原”“土壤”“呼吸”等词项成为独立特征，便于TF-IDF统计。若不分词，整条标题只能作为一个字符串，词项重合与权重计算都无从谈起。")
P("短标题分词也有明显局限。例如标题“CeO2纳米材料的可控制备及其催化氧化邻二甲苯的研究”中，“可控制备”被切为“控制”“备”，科学缩写和化学命名也容易被拆开。本设计保留jieba默认词典的确定性结果，没有根据最终相似度结果手工修改词典，以免把测试语料信息反向带入预处理。V2统一繁简并规范化后的题名平均长度约23.0字符，中位数21，最短8，最长60。")
H2("2.4停用词处理")
P("停用词一般指文本中频繁出现、但对区分主要内容贡献较小的词。汉语标题中“的”“与”“及”等虚词主要起语法连接作用，“基于”“研究”“分析”“影响”等词则常说明写作框架而不直接指向研究对象。去除这些词可以降低向量维度与偶然重合，使余弦分数更集中于主题词；但停用并非越多越好，过度删除会损失搭配关系，甚至使短标题没有有效特征。")
P("基础停用词表由stopwordsiso 0.7.1的中文表导出，共794个词条，涵盖常见虚词、代词、数词和标点。项目另外建立领域补充表，包含“基于”“面向”“研究”“分析”“探讨”“影响”“作用”“机制”“关系”等21个不重复词条，其中20个不在基础表中，合并后停用词集合共814词。分词时去除停用词与纯数字，并丢弃单字符ASCII噪声，保留的单字汉字、专业缩写和字母数字混合词仍可进入词表。")

# ----------------------------- 第三章 -----------------------------
END(markers[6])
H1("三、文本表示与相似度计算")
H2("3.1文本向量化方法概述")
P("机器学习算法通常以数值向量为输入，文本却是离散符号序列，因此需要把标题编码为固定维度的向量。词袋模型把文本看成词的集合，每一维对应词表中的词并记录出现次数，忽略了词序和语法，但简单直观。词袋的计数受高频普通词影响，不能体现不同词的信息量，常用TF-IDF等方法改进。")
P("TF-IDF由词频TF与逆文档频率IDF相乘构成，词在少数文档中出现时IDF较大，在该文档中出现较多时TF较大[[2]]。它属于稀疏词项表示，擅长发现共享专业词的标题，计算效率高且可解释，但不识别同义关系，也无法表达“降低”和“提高”在方向上的语义差别。本设计主实验选用它，既符合题目对分词、停用词与向量化的训练目标，也便于与编辑距离比较。")
P("分布式词向量方法Word2Vec通过上下文预测学习稠密向量，使语义相近的词在空间中接近[[7]]；GloVe进一步融合全局共现统计。它们可缓解词表稀疏，但每个词通常只有一个静态向量，不能区分多义词在不同语境中的含义。BERT等预训练Transformer模型利用双向注意力形成上下文相关的动态表示[[8]]，语义建模能力更强，但模型体积、部署成本和计算开销明显高于TF-IDF，短标题输入也受预训练语料影响。本设计在报告中比较这些方法，V1与V2主模型均采用轻量可解释的TF-IDF。")
H2("3.2 TF-IDF向量表示与计算")
P("设词t在标题d中的词频为tf(t,d)，包含该词的标题数为df(t)，语料标题总数为N。实现使用scikit-learn的平滑TF-IDF[[9]]，其基本形式为：")
FORMULA(r"\operatorname{tfidf}(t,d)=\operatorname{tf}(t,d)\times\left[\log\left(\frac{1+N}{1+\operatorname{df}(t)}\right)+1\right]", "3-1")
P("对每条标题先按2.3节形成有效词序列。V1基线在497条标题上得到497×2114矩阵、3422个非零项，密度约0.326%。V2在统一繁简后的977条标题上拟合，词表增至4069维，矩阵977×4069，共7468个非零项，密度约0.188%；其向量化器、IDF权重与标题向量一并保存到models/v2。每一行作L2归一化，使点积直接等于余弦相似度；未登录词覆盖率仍用于提示余弦可靠性。")
H2("3.3余弦相似度原理与结果")
P("把标题表示为非负TF-IDF向量后，两向量的夹角越小，词项权重分布越接近。向量空间模型及其余弦度量由Salton等人系统提出[[1]]。对非零向量A和B，余弦相似度为：")
FORMULA(r"\cos(A,B)=\frac{A\cdot B}{\|A\|_2\times\|B\|_2}", "3-2")
P("由于TF-IDF非负，余弦值位于0～1，1表示方向完全相同。若任一条标题没有命中词表中的有效词，其向量长度为零，除法没有定义，系统返回余弦不可用，而编辑距离仍可计算。两两阶段使用L2归一化后的稀疏矩阵乘积一次性得到全部结果，再取严格上三角i<j并对角线以外的123256个无序对，不会把同一标题对计算两次。")
P("V1基线全部标题对的余弦均值为0.003417，最大值为0.726664；119521对为0，只有3735对为正。零分占绝对多数，是因为语料跨越化学、生物、医学、心理、历史、文学、地球环境等多个领域，大多数不同领域标题没有共享有效词项。非零分数中也包含大量仅共享一两个常见专业词的弱相似，因此不能把任何一个正分都解释为高度相似。")
H2("3.4编辑距离相似度原理与结果")
P("编辑距离衡量把一个字符串改为另一个字符串所需的最少单字符编辑次数。Levenshtein距离允许插入、删除和替换一个字符，每次代价为1[[3]]。两个长度分别为m、n的字符串，其距离可由动态规划计算：d[i][j]表示前一字符串前i个字符转为后一字符串前j个字符的最小代价，边界为d[i][0]=i、d[0][j]=j，状态转移取插入、删除和替换三者最小值加代价。实现只保留上一行与当前行，空间复杂度为O(n)，时间复杂度为O(mn)。")
P("原始编辑距离属于差异量，越长越不相似；为与余弦同向比较，采用最长长度归一化并令距离0对应1：")
FORMULA(r"\operatorname{sim}_{\mathrm{edit}}(a,b)=1-\frac{d(a,b)}{\max(|a|,|b|)}", "3-3")
P("其中|a|和|b|为规范化后的字符数。V1基线全部标题对的原始距离最小2、中位数24、最大60，均值25.605；归一化编辑相似度均值0.037092，最大0.909091，59946对为零，63310对为正。编辑距离不依赖jieba词表，对“降雪／融雪”“有序／无序”等单字变化非常敏感，但同义改写会带来较大的字面距离，较长标题也通常累计更多编辑。")
jac = V2_PLOT["jaccard"]
P(f"V2在线模型在977条统一字形后的语料上重新计算476776个无序对。余弦均值{V2_SUMMARY['cosine']['mean']:.6f}、最大{V2_SUMMARY['cosine']['max']:.6f}，{V2_SUMMARY['cosine']['zero_count']}对为零、{V2_SUMMARY['cosine']['positive_count']}对为正；编辑相似度均值{V2_SUMMARY['edit_similarity']['mean']:.6f}、最大{V2_SUMMARY['edit_similarity']['max']:.6f}，{V2_SUMMARY['edit_similarity']['zero_count']}对为零、{V2_SUMMARY['edit_similarity']['positive_count']}对为正；原始编辑距离最小2、中位数25、最大60。Jaccard均值{jac['mean']:.6f}、最大{jac['max']:.6f}，非零{jac['nonzero']}对。V2分数分布较V1更稀疏，旧语料的阈值不能直接沿用，因此V2重新按自身P99与P97.5计算余弦下限0.095580、0.046871和编辑相似度下限0.166667、0.133333。")
H2("3.5两种方法的实验对比")
FIGURE(FIG / "02_similarity_distributions.png", 5.68, "图3-1  V2语料三种相似度的非零分数分布")
P("图3-1只展示V2正分分布，并在图内分别标注零分对数量。余弦正分均值约0.091，编辑相似度正分均值约0.064，Jaccard正分均值约0.030；三者整体均值都很低，呈现明显的零膨胀与长尾，说明V2语料中绝大多数标题对没有明显词项或片段重合，高分只是少数。")
FIGURE(FIG / "03_method_comparison.png", 4.65, "图3-2  V2语料476776组标题对的余弦与编辑联合分布")
rho2 = V2_PLOT["spearman_cosine_vs_edit"]
P(f"图3-2用六边形分箱展示V2全部476776个点，颜色对数量取对数。余弦与编辑相似度的Spearman秩相关为{rho2:.4f}，整体仅弱正相关；余弦与Jaccard约{V2_PLOT['cosine_vs_jaccard']:.3f}，编辑与Jaccard约{V2_PLOT['edit_vs_jaccard']:.3f}。多数点靠近原点，高分案例在右上角形成少量离群分布，说明三种度量对“谁更相似”的排序并不一致，需要并列解释。")
TABLE("表3-1  2014～2017年发表标题的相似度汇总", ["指标", "余弦相似度", "编辑相似度"], [
    ["标题数／对子数", "233／27028", "233／27028"],
    ["均值", "0.003347", "0.036795"],
    ["最大值", "0.654420", "0.666667"],
    ["零分对子数", "26239", "13209"],
    ["正值对子数", "789", "13819"],
    ["Spearman相关系数", "0.154957", "0.154957"],
], [1.95, 1.80, 1.80])
P("表3-1记录了任务书所关注年份范围的对照结果。2014、2015、2016、2017年分别有52、65、65、51条，共233条、27028对。该子集余弦均值0.003347、最大0.654420，零分26239对；编辑相似度均值0.036795、最大0.666667，零分13209对；编辑距离中位数24。与全部497条语料的整体规律一致，且再次表明样本最多的2015、2016年对均值有较大影响。由于年份不是学生年级，表中结果仅作为公开题录年份分组的实证记录。")
P("代表案例可以直观显示两种度量的差别。“音乐结构对紧张感加工的影响”与“调性结构对音乐紧张感的影响”共享音乐、结构、紧张感等主题词，余弦为0.726664；两串规范化后最长长度为13，编辑距离6，编辑相似度为0.538462。两词顺序不同、局部替换较多，所以编辑观点认为它们没有词项观点那么接近。")
P("“1960-1985年美国对坦桑尼亚政策的演变”与“美国对利比亚政策的演变（1951-1980）”余弦约0.6453，编辑相似度却只有约0.0476。两者都谈美国对外政策演变，共享词权重不低，但国名和年份不同，字符替换与顺序差异几乎遍及全串。相反，“1966-2011年间欧亚大陆降雪时空变化特征”与“1966-2011年欧亚大陆融雪时空变化特征”仅有个别字不同，编辑距离2、编辑相似度0.909091，直观体现近重复题名的检测能力。")
P("余弦能按词项权重比较主题重合，计算快且可解释，但忽略词序，难识别无共词的近义表述。编辑距离对字序和局部改动敏感，适合近重复检测，但同义替换得分低、受长度影响且计算较慢，二者互补。")

H2("3.6字符二元组与分档复核")
P("Jaccard使用与编辑距离相同的规范化题名，提取每两个相邻字符作为片段，计算两个片段集合的交集与并集大小之比。去重后的集合反映局部字符重合，保留片段内的顺序，忽略片段间的全局顺序。规范化后长度为一时使用单字符集合。")
jaccard = AUDIT["metrics"]["jaccard"]
rank_correlation = AUDIT["spearman"]
P(f"在原始语料全部{AUDIT['pair_count']}对题名中，Jaccard有{jaccard['nonzero']}对非零，均值{jaccard['mean']:.5f}，最大值{jaccard['max']:.5f}。它与余弦、编辑相似度的Spearman相关分别为{rank_correlation['cosine_vs_jaccard']:.3f}和{rank_correlation['edit_vs_jaccard']:.3f}。欧亚大陆降雪与融雪的例子在编辑和Jaccard中均排得很高，但两个标题的研究变量不同，审阅判为相关。")
review = AUDIT["manual_review"]["stratified_label_counts"]
P(f"在三种分数的分位区间内固定种子分层抽样，隐藏分数后由Codex逐对审阅。以对象和问题基本相同判为近似，共享具体主题但主要变量或范围有实质差异判为相关，仅有套语、时间或地名等重合判为不同。52组分层样本中，近似{review['close']}组、相关{review['related']}组、不同{review['different']}组。另有9组高分诊断案例单独记录。")
P("在原高分区下限P99及以上的分层样本里，余弦19组、编辑18组、Jaccard 18组，各只有1组近似。将下限提高到P99.9后，各分数仍有3组判为不同。该分层样本偏重高分且未独立复标，用于检查分档的误读风险。页面将余弦和编辑的分档标为高分区与较高分区，Jaccard直接显示分数。")
FIGURE(FIG / "10_threshold_review.png", 5.55, "图3-3 三种分数在高分区的分层审阅构成")

# ----------------------------- 第四章 -----------------------------
END(markers[7])
H1("四、基于K-means的标题聚类")
P("本章以在线V2的词级K=8为主模型，说明无监督划分、参数选择、聚类结果与局限，再通过词级和字符级对照解释为什么保留词级表示作为服务默认。")
H2("4.1算法原理与特征选择")
P("K-means是经典的无监督聚类方法。给定n个未带标签的样本和指定的簇数K，算法把样本划分为K个簇，使每个样本到所属质心的距离平方和尽可能小[[4]]。目标函数可写为：")
FORMULA(r"J=\sum_{k=1}^{K}\sum_{x\in C_k}\|x-\mu_k\|_2^2", "4-1")
P("其中Ck为第k簇，μk为该簇样本均值即质心。标准Lloyd迭代包括初始化质心、按最近质心分配样本、用簇内均值更新质心、重复直到分配或目标函数稳定。初始点会影响局部最优，k-means++通过让新中心尽量远离已有中心改善初始化[[5]]。本设计使用scikit-learn实现，随机种子固定42，n_init=20表示独立初始化20次并保留目标函数最优的一次。")
P("V2聚类特征采用第三章统一繁简后的词级TF-IDF矩阵，维度为977×4069。每行L2范数为1，因此欧氏距离平方等于2减2倍余弦相似度，距离近等价于与质心的余弦方向近。编辑距离需两两计算且不直接给出固定维度表达，所以不作为K-means输入；K-means作用于原始稀疏TF-IDF向量，在线服务可把任意新标题转换为同维向量后预测最近质心。整个拟合过程没有使用学科标签，属于无监督学习。")
H2("4.2参数选择与聚类过程")
P("K-means需要预先给定簇数。V2对K=2～10逐一拟合，记录簇内平方和Inertia、欧氏轮廓系数、最小簇规模与最大簇占比。轮廓系数同时考虑样本与同簇其他点的平均距离及与最近异簇的平均距离，取值范围为−1～1，越大表示簇内紧、簇间远[[6]]。每个K用42、7、19、73、109五个随机种子，每种子n_init=20，并计算不同种子分区的平均ARI；977条标题的轮廓系数由预计算欧氏距离矩阵得到。")
TABLE("表4-1  V2词级模型候选K的实际运行指标", ["K", "Inertia", "轮廓系数", "最小簇"], [
    ["2", "968.905", "0.002773", "35"],
    ["3", "965.996", "0.002524", "35"],
    ["4", "963.173", "0.003080", "35"],
    ["5", "961.613", "0.003110", "27"],
    ["6", "958.578", "0.003731", "24"],
    ["7", "957.527", "0.003319", "21"],
    ["8", "954.018", "0.004754", "24"],
    ["9", "950.993", "0.005188", "16"],
    ["10", "949.875", "0.005191", "16"],
], [0.75, 1.65, 1.65, 1.45])
P("图4-1左图Inertia随K增加持续下降，没有明显陡降后转平的肘点，K从7增至8只减少约3.51。右图灰色柱表示未通过规模门槛：要求最小簇至少max(8, ⌈977×2%⌉)=20条，且最大簇占比不超过75%。K=2～5最大簇过集中，K=7最大簇占76.0%超过上限，K=9与10最小簇只有16条。最终仅K=6与K=8通过门槛，而K=8轮廓系数0.004754高于K=6的0.003731，因此选择K=8并固定种子42作为在线V2。")
FIGURE(FIG / "04_clustering_k_selection.png", 5.68, "图4-1  V2词级K-means的Inertia、轮廓系数与规模门槛")
P("该选择不是只取轮廓系数最大值：K=9与10虽然略高，却把少量短尾题名拆成过小簇；K=7略高的轮廓系数也因最大簇过大被排除。K=8在预先设定的规模约束内取得最高轮廓系数，但数值仍接近零，说明它只是可复核协议下较合适的候选。")
H2("4.3聚类结果分析")
TABLE("表4-2  V2词级K=8各类簇规模与代表词", ["簇号", "数量", "主要代表词", "主题倾向"], [
    ["0", "678", "台湾、行为、学习、教学", "综合混合"],
    ["1", "44", "特征、中国、变化、时空", "生态与地理"],
    ["2", "82", "为例、设计、公司、系统", "企业与应用"],
    ["3", "37", "合成、取代、衍生物、催化", "有机合成"],
    ["4", "54", "创作、中心、论述、水墨", "艺术与人文"],
    ["5", "29", "工作、压力、防疫、护理", "健康与职场"],
    ["6", "24", "美国、政策、演变、国际", "国际与政策"],
    ["7", "29", "功能、执行、基因、蛋白", "生物与农业"],
], [0.65, 0.65, 2.65, 1.35])
P("表4-2按各簇质心权重列出V2的主要特征。簇1集中在生态、地理、时空变化；簇2围绕公司、设计、系统与策略；簇3为有机合成；簇4偏向艺术创作与人文论述；簇5涉及工作压力、护理与防疫；簇6集中于国际关系与政策演变；簇7包含基因、蛋白、功能和执行等生物农业特征。簇0规模678条，混合了行为学习、教学、台湾、甘肃、健康、技术与氧化等词，并非单一主题。")
H2("4.4聚类效果与局限讨论")
P("V2的整体轮廓系数为0.004754，比V1的0.007007更低。数值接近零，表明平均来看，样本与本簇其他样本的距离和它与最近其他簇样本的距离相近。簇0包含678条，约占69.4%，其余七簇合计299条，最大簇比V1更集中。扩大来源使簇内同时混入台湾与大陆机构的用语差异，整体语义分离度没有改善。")
P("造成弱聚类的原因主要有三方面。第一，题名平均仅23个规范化字符，在4069维词表中每条约7.64个非零项，稀疏向量之间容易正交。第二，两套来源抽样方式与学科分布不同，来源措辞、繁体转简后的残留词形与地方用语会形成额外变量。第三，TF-IDF强调词项，忽略词序与同义关系，K-means又偏好紧凑的球形簇，而真实主题层次重叠、长尾明显。跨种子平均ARI约0.346也说明换随机种子后分区并不高度稳定。")
P("V2在线页面对新标题给出最近质心所在簇及高权重词，仅作为主题概览与检索提示，不把它解释为置信度或权威学科分类。V1的K=7模型与投影继续保留在models/v1用于回滚和版本对照，但不再作为说明书的当前模型图表。")
H2("4.5词级与字符级表示对照")
P("词级和字符级TF-IDF在原始与扩展语料内使用同一批题名。词级沿用jieba分词和停用词，字符级从规范化题名提取连续2至3字符片段。扩展语料用OpenCC统一繁简字形，两类表示均作L2归一化并用稀疏向量拟合K-means。每个K使用5个随机种子，每个种子执行20次初始化。")
P("设定两个簇大小门槛。最小簇至少8条并达到样本数的2%（向上取整），最大簇至多占75%，以便审阅各簇且避免大部分标题集中在同一个簇。先按簇规模筛选，随后按轮廓系数选取K，同时记录惯性降幅、Calinski–Harabasz指数、Davies–Bouldin指数和不同种子分区的ARI[[13]]。")
comparison_rows = []
for corpus_key, corpus_name in (("original", "原始"), ("expanded", "扩展")):
    corpus = COMPARISON["corpora"][corpus_key]
    for feature_key, feature_name in (("word", "词级"), ("character", "字符级")):
        selected = corpus[feature_key]["selected"]
        comparison_rows.append([
            corpus_name, feature_name, selected["k"], f"{selected['silhouette']:.5f}",
            f"{selected['max_cluster_share']:.1%}", f"{selected['stability_mean_ari']:.3f}",
        ])
TABLE("表4-3 两套语料的词级与字符级对照", ["语料", "表示", "K", "轮廓系数", "最大簇", "平均ARI"],
      comparison_rows, [0.68, 0.8, 0.5, 1.15, 1.08, 1.12])
FIGURE(FIG / "07_clustering_representation_comparison.png", 5.5, "图4-2 原始与扩展语料的词级、字符级K选择与稳定性证据")
P("表4-3表明，字符表示在两套语料上都降低了最大簇占比，轮廓系数和跨种子ARI也随之下降。扩展语料上，词级和字符级的Davies–Bouldin指数分别为7.98和12.03，Calinski–Harabasz指数分别为2.80和2.32。在字符质心中还能看到“之研究”“合成”“201”等混合特征。综合轮廓系数、分离度与稳定性，最终把扩展语料上的词级K=8训练为在线V2模型，字符级保留为实验对照。")
v2_sizes = "、".join(str(V2["clustering"]["cluster_sizes"][str(i)]) for i in range(V2["clustering"]["k"]))
P(f"正式产物models/v2包含{V2['title_count']}条题名，其中OpenAlex {V2['provider_counts']['OpenAlex']}条、NDLTD {V2['provider_counts']['NDLTD']}条；词级TF-IDF为{V2['tfidf']['vocabulary_size']}维，{V2['tfidf']['nnz']}个非零项。K-means使用种子42、n_init=20，轮廓系数{V2['clustering']['silhouette_euclidean']:.6f}，五种子平均ARI {V2['clustering']['stability_mean_ari']:.3f}。规模门槛为20条，实际最小簇24条。八个簇规模依次为{v2_sizes}，最大簇678条约占69.4%。V2扩大了来源与学科覆盖，但最大簇比V1更集中，轮廓系数仍接近零，说明扩大语料并未自动带来清晰的语义簇。")
FIGURE(FIG / "09_v2_clusters.png", 5.68, "图4-3 V2在线模型的簇规模、代表词与SVD投影")
P("图4-3左侧显示簇0包含678条，混合了行为、学习、教学、台湾、甘肃、氧化、健康和技术等不同词项；右侧投影中多数点仍集中在原点附近，只有少数主题较专门的簇沿主轴伸开。其余簇分别出现生态时空变化、设计与企业资料、有机合成、艺术创作、工作压力防疫、国际政策演变以及生物基因等特征。该图既帮助理解V2的在线簇归属，也直观暴露最大混合簇的问题。")

# ----------------------------- 第五章 -----------------------------
H1("五、代码实现、问题诊断与优化").paragraph_format.page_break_before = True
H2("5.1系统实现与运行环境")
P("项目使用Python开发，实验环境为Windows 11、Python 3.13.1，主要依赖jieba 0.34、NumPy 2.2.6、SciPy 1.16.2、scikit-learn 1.7.2、RapidFuzz 4.0.1、Flask 3.1.3与ECharts 5.6.0等。离线脚本、推理包、前端静态资源和测试分别放在scripts、src/title_sim、tests等目录，模型优化前后对比脚本可独立复现实验。")
P("离线流程由多个可重复运行的脚本组成：下载脚本保留OpenAlex查询参数、分页和响应快照；清洗脚本输出CSV与审计摘要；scripts/train.py保存V1基线；scripts/compare_clustering.py比较多套聚类方案；scripts/train_v2.py按已验证配置生成models/v2。V2目录保存vectorizer.joblib、kmeans.joblib、title_matrix.npz、stopwords.json、977条标题清单、簇坐标和metadata.json，包含OpenCC版本、种子、阈值、数据血缘与聚类证据。图5-1概括了离线拟合到在线推理的实际数据流。")
FIGURE(FIG / "08_v2_model_architecture.png", 5.68, "图5-1 V2离线拟合、模型产物与在线推理流程")
P("在线后端采用应用工厂create_app，在启动时加载模型一次，为每个请求生成request_id。GET /api/health检查模型就绪，GET /api/model-info返回版本与规模，POST /api/compare比较两条标题，POST /api/similar返回Top-K邻居与最近簇，GET /api/clusters提供展示点。输入为空、超过200字符、不含字母数字汉字或top_k不在1～50时返回结构化400错误。服务不保存用户历史，也没有登录和数据库依赖，适合课程本地演示。")
P("前端用ECharts仪表显示余弦、编辑与Jaccard三个分数。相似检索用分组条形图比较Top-K结果，聚类图谱用散点和簇规模卡片展示V2词级K-means结果。移动端测试检查了比较与检索页面的横向边界。图5-2为V2在线时的Chrome浏览器运行截图，可看到余弦0.704、编辑相似度0.538和Jaccard 0.412。")
FIGURE(SHOTS / "02_compare.png", 5.15, "图5-2  V2模型下Flask与ECharts双题比较页面实际运行效果")
H2("5.2基线实现及问题诊断")
P("任务书提到根据所提供的代码指出问题，但实际工作区没有教师提供的待修代码，因此项目先自行编写以正确、易读为目标的基线实现，再把它作为诊断与优化对象。基线先完成与优化版相同的读取、预处理和一次TF-IDF拟合，得到497×2114矩阵并转为稠密二维数组，随后对每个i<j标题对分别调用余弦函数和动态规划编辑距离函数。这样既保证输入与算法定义一致，也把比较集中在逐对相似度计算阶段。")
P("结合运行结果，基线的主要问题不是数学公式错误，而是计算组织和实现效率。余弦函数对每对标题都用Python标量循环遍历2114维稠密向量，并在每次调用中重新累计A·B、‖A‖²和‖B‖²；实际非零项只有3422个，密度0.326%，绝大部分乘0操作被重复执行，范数也被反复计算。该实现可读性好、适合教学对照，但时间复杂度高且没有利用稀疏性。编辑距离采用标准滚动数组双层Python循环，逻辑正确但字符比较和列表索引都在解释器层执行，123256对累计的编辑次数很大；它的时间随标题长度乘积增长，也不能用余弦矩阵替代。")
P("其他工程问题包括：原始OpenAlex语言标签不可信，若直接使用会混入英文标题，需要建立可审计筛选；词级模型遇到未登录词可能得到零向量，若仍输出0分或强行排序会误导用户，需要显式检测并提示；离线与在线若分别维护停用词和分词规则容易不一致，需要随模型保存停用词集合并复用同一预处理类；K-means的随机初始化可能造成结果变化，需要固定随机种子与多次初始化。上述问题分别在数据脚本、推理服务、模型产物和聚类配置中处理。")
H2("5.3优化措施")
P("余弦优化利用TF-IDF矩阵每行已经L2归一化的事实，直接在压缩稀疏行矩阵上计算一次X·Xᵀ。矩阵乘积由SciPy底层稀疏内核完成，只遍历非零元素，一次得到497×497余弦矩阵，再按上三角索引取出123256对，天然复用每次点积与范数，避免Python逐对循环和稠密零值乘法。")
P("编辑距离优化保留相同Levenshtein定义与归一化公式，将Python标量动态规划替换为RapidFuzz的C++位并行实现。它把模式字符串的字符位置压缩为机器字位掩码，用位运算并行更新动态规划状态，并具有原生代码速度。优化没有用近似算法、长度截断或阈值跳过候选，因此每一对的原始距离仍是精确值。")
P("滚动行编辑距离的时间开销随两串长度的乘积增长。扩展实验用24、128、512及2048字符的合成文本测试长度影响。短串上RapidFuzz快于本项目的Jaccard实现。对2048字符长串，预先生成字符二元组集合后Jaccard更快，临时构造两侧集合则耗时更多。在线检索缓存语料的集合，并为返回候选提供Jaccard分数。")
P("在线阶段同样复用离线成果：Flask默认加载models/v2，启动时反序列化向量化器和K-means并加载977条稀疏向量；查询先执行OpenCC繁转简，再按与离线相同的jieba与停用词规则处理。双题比较计算三种分数，单标题检索用一次矩阵向量乘法得到与977条候选的余弦，再用原生编辑距离计算排序所需分数并补充Jaccard。若查询向量为零，余弦标记为不可用，检索改按编辑相似度排序。V2加载实测约1.5秒，首次请求初始化jieba后同类请求通常为毫秒级。")
H2("5.4优化前后复测与性能分析")
P("基准脚本scripts/benchmark.py对两种实现使用同一497条V1语料、同一预处理和同一TF-IDF矩阵，只对两两打分阶段计时。基线运行一次完整流程，优化版预热后重复5次取中位数，以降低系统调度波动。余弦、编辑距离分别计时并求和，另外将两版逐对输出做数值比较。实际结果见表5-1与图5-3。V2沿用相同的稀疏余弦与位并行编辑距离实现；本次打包V2时，476776对的余弦矩阵计算约7毫秒、编辑距离约368毫秒，正式性能结论仍采用V1的可重复基准。")
TABLE("表5-1  基线版与优化版逐对计算耗时", ["阶段", "基线/ms", "优化/ms", "加速比"], [
    ["余弦矩阵", "31990.9", "2.1", "15234×"],
    ["编辑距离", "8007.0", "94.3", "84.9×"],
    ["合计", "39997.8", "95.9", "417×"],
], [1.45, 1.55, 1.55, 1.25])
FIGURE(FIG / "06_benchmark_comparison.png", 5.25, "图5-3  V1基线优化实验：123256组标题对的两种实现耗时")
P("基线余弦31990.9毫秒、编辑距离8007.0毫秒，合计39997.8毫秒，约40.0秒。优化版五次合计依次为87.5、95.9、154.1、119.0、88.6毫秒，中位数95.9毫秒；对应余弦中位2.1毫秒，编辑距离中位94.3毫秒。余弦加速约15234倍，编辑距离约84.9倍，合计约417倍。单次基线受Python解释执行和缓存状态影响，但量级差距足够稳定；优化版几次较高值可能来自后台调度或内存缓存波动，报告保留所有重复结果而非只挑最快一次。")
P("正确性方面，两版余弦最大绝对差约2.22×10⁻¹⁶，属于双精度浮点舍入；123256对编辑距离逐一相同，归一化编辑相似度最大差为0。可见优化带来的巨大收益来自稀疏表示、减少重复计算、原生位并行算法和内存访问改进，而不是通过降低精度或改变算法定义换取速度。影响性能的主要因素包括语料规模n造成的O(n²)对子增长、向量维度与稀疏度、Python循环开销、编辑距离中的字符串长度和原生扩展效率。")
P("调优过程中遵循先测量后修改的原则。最初也考虑过仅缓存向量范数或改用NumPy逐对点积，但缓存范数仍是逐对调用，稠密表示也没有利用99%以上零元素；最终采用一次性稀疏矩阵乘法，使余弦从逐对函数调用转为整体线性代数运算。编辑距离没有用近似的长度差估计替代，而是保持精确计算并调用位并行实现。服务端另处理了零向量、未登录词、输入校验和移动端图表布局等问题，使优化不只体现在离线毫秒数，也体现在可用的在线交互中。")
H2("5.5数据安全、工程伦理与行业规范")
P("数据阶段只采集公开学术题录中的标题、年份、来源和标识，不收集作者姓名、学号或其他个人信息。原始快照、下载条件、许可与清洗规则均可追溯，未绕过登录、验证码或付费访问控制。OpenAlex部分排除大量英文误标、合并重复条目；新增NDLTD题名只保留公开书目字段，原始繁体题名、毕业学年度、学校、系所和链接均保留。V2最终覆盖977条，但两套来源的抽样方式不同且学科不均，报告仍明确其不能代表全部中文论文题名总体。")
P("在线V2的高分区、较高分区按977条语料的余弦P99/P97.5下限0.095580/0.046871、编辑相似度P99/P97.5下限0.166667/0.133333重新标定；它们只描述在V2语料内的相对位置。对V1原始语料61组题名的分层复核表明，即使分数很高也可能只是共享年份、地名或套语，研究问题并不相同。页面采用“高分区／较高分区”措辞，Jaccard保留连续分数，避免将统计分位误读为准确率。")
P("在技术经济与规范方面，选用CPU即可运行的稀疏算法和轻量Flask服务，避免为课程题目引入不必要的大模型训练成本。代码记录依赖版本和随机种子，模型与数据带版本保存，日志使用请求编号追踪但默认不记录完整标题原文。第三方jieba、scikit-learn、RapidFuzz、ECharts等遵循各自开源许可，参考文献仅列真实公开资料。通过透明报告局限、保护数据来源与尊重知识产权，体现了工程实践中的责任意识。")

# ----------------------------- 设计总结 -----------------------------
END(markers[8])
H1("设计总结")
P("本课程设计完成了中文论文标题相似度检测与聚类的全流程，并最终交付V2在线模型。数据方面从OpenAlex严格筛选497条，再加入国家图书馆480条公开题名，经OpenCC统一后形成977条正式V2语料；文本方面实现jieba分词、814个停用词、词级TF-IDF与稀疏表示；相似度方面对V2语料476776个无序对计算余弦与编辑距离，并用Jaccard补充字符片段证据。")
P("实验得到三个主要结论。第一，余弦、编辑距离与Jaccard从不同角度刻画相似性，分数相关较弱，高分案例还需人工判断研究对象和问题是否相同。第二，短标题词项稀疏，V1的K=7与V2的K=8轮廓系数分别约0.0070和0.0048，V2最大混合簇反而占69.4%，聚类边界弱是必须保留的真实结论。第三，字符级表示可缩小最大簇，但稳定性和分离指标下降，因此最终选择扩展语料上的词级K=8作为在线主模型。")
P("工程实现方面，自研基线版把数学定义直接写成Python循环，耗时约40.0秒；稀疏矩阵与位并行优化后中位数95.9毫秒，约加速417倍且结果一致。models/v2保存977条标题向量、4069维词表、8个簇中心、OpenCC口径、重新标定的阈值与数据血缘；Flask默认加载V2，V1可回滚。ECharts页面同时展示三种分数、相似邻居和聚类图谱，测试与日志使数据、模型和服务版本可核对。")
P("本设计新增的Jaccard、多随机种子ARI、CH、DB和61组分层审阅提高了证据完整度，也揭示共有年份、套语和来源差异可能影响分数。扩展数据按系所与学年度分层抽样，审阅为单审阅者结果，不能当作有监督标签训练分类器。后续可在更多来源上比较预训练句向量和有监督相似判定，但需先建立独立人工标注与更可靠的评价集。")

# ----------------------------- 参考文献 -----------------------------
END(markers[9])
H1("参考文献")
REFERENCES = [
    "[1] SALTON G, WONG A, YANG C S. A vector space model for automatic indexing[J]. Communications of the ACM, 1975, 18(11): 613-620. DOI:10.1145/361219.361220.",
    "[2] SPARCK JONES K. A statistical interpretation of term specificity and its application in retrieval[J]. Journal of Documentation, 1972, 28(1): 11-21. DOI:10.1108/eb026526.",
    "[3] LEVENSHTEIN V I. Binary codes capable of correcting deletions, insertions, and reversals[J]. Soviet Physics Doklady, 1966, 10(8): 707-710.",
    "[4] MACQUEEN J. Some methods for classification and analysis of multivariate observations[C]//Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability. Berkeley: University of California Press, 1967, 1: 281-297.",
    "[5] ARTHUR D, VASSILVITSKII S. k-means++: the advantages of careful seeding[C]//Proceedings of the Eighteenth Annual ACM-SIAM Symposium on Discrete Algorithms. New Orleans: SIAM, 2007: 1027-1035.",
    "[6] ROUSSEEUW P J. Silhouettes: a graphical aid to the interpretation and validation of cluster analysis[J]. Journal of Computational and Applied Mathematics, 1987, 20: 53-65. DOI:10.1016/0377-0427(87)90125-7.",
    "[7] MIKOLOV T, CHEN K, CORRADO G, et al. Efficient estimation of word representations in vector space[EB/OL]. arXiv:1301.3781, 2013. https://arxiv.org/abs/1301.3781.",
    "[8] DEVLIN J, CHANG M W, LEE K, et al. BERT: pre-training of deep bidirectional transformers for language understanding[C]//Proceedings of NAACL-HLT 2019. Minneapolis, 2019: 4171-4186. DOI:10.18653/v1/N19-1423.",
    "[9] PEDREGOSA F, VAROQUAUX G, GRAMFORT A, et al. Scikit-learn: machine learning in Python[J]. Journal of Machine Learning Research, 2011, 12: 2825-2830.",
    "[10] PRIEM J, PIWOWAR H, ORR R. OpenAlex: a fully-open index of scholarly works, authors, venues, institutions, and concepts[EB/OL]. arXiv:2205.01833, 2022. https://arxiv.org/abs/2205.01833.",
    "[11] fxsjy. jieba[CP/OL]. https://github.com/fxsjy/jieba, 2026-12-30.",
    "[12] 國家圖書館. 臺灣博碩士論文知識加值系統書目[DB/OL]. https://data.gov.tw/dataset/14024.",
    "[13] SCIKIT-LEARN. Clustering performance evaluation[EB/OL]. https://scikit-learn.org/stable/modules/clustering.html.",
]
for ref in REFERENCES:
    paragraph = locate(doc.add_paragraph())
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    fmt = paragraph.paragraph_format
    fmt.left_indent = Pt(24)
    fmt.first_line_indent = Pt(0)
    fmt.space_before = Pt(0)
    fmt.space_after = Pt(4)
    fmt.line_spacing = 1.18
    set_font(paragraph.add_run(ref), size=10.5)

# ----------------------------- 致谢 -----------------------------
END(None)
H1("致  谢")
P("本课程设计从选题、数据处理到代码优化和报告撰写，得到了纪东升老师的指导。老师对课程任务、算法要求和工程规范的讲解，使本设计能够在完成基本功能的同时关注实验口径、结果解释与文档质量，在此表示感谢。")
P("感谢计算机与通信学院提供的学习环境，也感谢在资料查阅、程序调试和报告讨论中给予帮助的同学。通过对公开数据、经典算法与工程实现的亲手实践，我加深了对自然语言处理、无监督学习和软件性能优化的理解，这为后续课程学习和工程实践积累了经验。")

doc.save(OUTPUT)
print(f"saved {OUTPUT} ({OUTPUT.stat().st_size} bytes)")
