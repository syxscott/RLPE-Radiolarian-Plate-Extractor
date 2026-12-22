"""Serialize grouped rows and audit notes into an xlsxwriter workbook."""

import verify_stage_format as VF

from .constants import AUTO_ACCEPT, HEADERS, WIDTHS


def write_workbook_contents(
    wb,
    sheets,
    ordered,
    stats,
    stage_src,
    *,
    src_name,
    band,
    vf=VF,
):
    """Populate workbook sheets without owning the workbook lifecycle."""

    # 模板同款:Times New Roman 11,素表头(无加粗/填充/边框),无筛选
    def tfmt(**kw):
        return wb.add_format({"font_name": "Times New Roman", "font_size": 11, **kw})

    hdr = tfmt()
    num = tfmt(num_format="0.000000")
    f_g = tfmt(font_color="#008000")  # 绿:本图板自己的文本里有
    f_p = tfmt(bg_color="#E2EFDA")  # 浅绿底:只在论文其他位置找到
    f_r = tfmt(font_color="#C00000")  # 红:有误/空缺已修改补上
    f_b = tfmt(bg_color="#FF8080")  # 黑字红底:疑误未改
    MARK_FORMATS = {"g": f_g, "p": f_p, "r": f_r, "b": f_b}

    for name in ordered:
        rws = sheets[name]
        ws = wb.add_worksheet(name[:31])
        ws.set_landscape()
        ws.fit_to_pages(1, 0)
        ws.repeat_rows(0)
        for ci, h in enumerate(HEADERS):
            ws.write_string(0, ci, h, hdr)
            ws.set_column(ci, ci, WIDTHS[ci])
        for ri, rv in enumerate(rws, start=1):
            row, marks = rv["row"], rv["marks"]
            for ci, v in enumerate(row):
                fmt = MARK_FORMATS.get(marks.get(ci))
                # 2026-12-14 (audit exporters P1-2): columns 8/9 are the
                # ORIGINAL longitude/latitude copied from the paper and
                # 10/11 are the normalised lng/lat. Only the latter were
                # written as numbers, so the same concept shipped as two
                # cell types - Excel refuses to sort/plot/filter the text
                # pair and reports "number stored as text".
                if ci in (8, 9, 10, 11) and isinstance(v, (int, float)) and not isinstance(v, bool):
                    ws.write_number(ri, ci, v, num)
                elif v == "":
                    ws.write_blank(ri, ci, fmt)  # 空格上的红底也要看得见
                else:
                    ws.write_string(ri, ci, str(v), fmt)

    # —— 说明 sheet ——
    ws = wb.add_worksheet("说明")
    ws.set_column(0, 0, 64)
    ws.set_column(1, 1, 110)
    wrapf = wb.add_format({"text_wrap": True, "valign": "top"})
    lg = wb.add_format({"font_color": "#008000"})
    lp = wb.add_format({"bg_color": "#E2EFDA"})
    lr = wb.add_format({"font_color": "#C00000"})
    lb = wb.add_format({"bg_color": "#FF8080"})
    kept = stats["rows_total"] - stats.get("rows_dropped_not_auto_accept", 0)
    band_line = (
        "只含验证层自动放行(auto_accept)的行,可直接作为上传底稿;其余 "
        f"{stats.get('rows_dropped_not_auto_accept', 0)} 行未入表。"
        if band == AUTO_ACCEPT
        else "全部行入表供人工复核(行守恒);备注列的「门控:」注明每行是否已被验证层自动放行,"
        "只有「自动放行」的行可以不经人工复核直接使用。"
    )
    trunc = []
    if stats.get("paper_pool_truncated"):
        trunc.append(f"论文文本池 {stats['paper_pool_truncated']} 篇")
    if stats.get("pdf_text_truncated"):
        trunc.append(f"PDF 全文 {stats['pdf_text_truncated']} 篇")
    notes_rows = [
        ("数据来源", f"{src_name}(源 {stats['rows_total']} 行,入表 {kept} 行)"),
        ("验证闸门", band_line),
        (
            "参考格式",
            "《二三叠放射虫数据库.xlsx》,以其 Carnian 表人工核验行(蓝字)的格式为准:"
            "鉴定只写分类名不写命名人;Family/Order 大写,核实无谱系的写 NA;"
            'Ref 用 "姓氏, 年份/姓氏 & 姓氏, 年份/姓氏 et al., 年份"',
        ),
        (
            "三色核查图例",
            "绿色字体=取值出现在本图板自己的文本里(图注全文/图板OCR/标签区OCR);"
            "浅绿底=只在该论文的其他位置找到(页面上下文/其他行文本/PDF全文),"
            "证明这个名字或数值确在论文里,不证明它属于本图板;"
            "红色字体=原格有误或空缺,已修改/补上(补值取自论文文本/结构化字段,逐行记备注);"
            "黑字红底=疑误但无法修正(阳性错误信号),内容保持原样;"
            "不染色=无法核验或源文献本身无此信息(空缺不动,不造数据)。"
            "逐格标记另存为同名 .marks.jsonl",
        ),
        (
            "补充规则(sweep3)",
            "论文级单一值继承+正文检出,只用于单剖面论文:该论文某字段仅一个值且经 PDF 原文核实"
            "(扫描件须至少2行的本图板文本各自出现该值)→ 下填给该论文的空行;"
            "产地串若与论文属名相同判为提取噪声拒填;"
            "构造带(Terrane/Belt/Nappe等)/省州/论文坐标从论文正文检出,仅恰有一处才填;"
            "所有下填都是红色可审计,与模板核验行把剖面信息整列下填的惯例一致;"
            f"因多剖面而跳过的步数 {stage_src.get('inherit_skipped_multi_section', 0)}",
        ),
        (
            "核查标准",
            "与论文原文一致(用户指定;不拿权威分类库当标准)。两轮核查:"
            "①本图板文本/论文文本池;②第一轮未核验的格直接读取论文 PDF 全文"
            "(PyMuPDF 文本层,命中为浅绿底,扫描件如实保持未染色)。核查对象=时代/"
            "生物带/国家/剖面/样品号/岩性/组名/鉴定/属/科/目/引文/论文坐标;"
            "State/Tectonic belt 源文献无提取,空着不管",
        ),
        (
            "行守恒",
            f"源数据 {stats['rows_total']} 行,入表 {kept} 行(含无种名/非放射虫属行),"
            f"其中有种名 {stats.get('species_filled', 0)} 行",
        ),
        (
            "Modified stage 规则",
            "四层取值:①ma区间(上下界须齐全)→ICS最细包含单元 ②chronostratigraphy原文→ICS阶名"
            "(early/late 限定词照原文保留) ③geology age字段 ④本行文本时代词检测;"
            "区域阶名(如 Julian)不擅自换算;均无 → 「未定时代」sheet",
        ),
        ("时代换算表", "PBDB scale=1(ICS 官方边界,ics_timescale.json),容差 ±0.5 Ma"),
        (
            "文中鉴定",
            "提取原文的分类名,尾部命名人/年份已按参考库核验行格式删除"
            f"(本版共删 {stats.get('author_stripped', 0)} 行,删除动作逐行记入备注;"
            "原文完整保留在源文件)",
        ),
        (
            "修改鉴定",
            "仅当种名经 PBDB+GBIF 三重确认(mapping_final.json species_verified)才写规范双名,否则留空",
        ),
        ("Genus", "属名:resolved_radiolarian 写权威规范拼写;其余保留原词,备注注明判定"),
        (
            "Family/Order",
            "PBDB 分类树谱系,大写;有谱系记录但该级缺失写 NA(参考库惯例),谱系查不到留空,不猜",
        ),
        ("经度/纬度(原文)", "论文文本提取的坐标(geology_links)"),
        ("lng/lat", "管线三级 geocode 结果(衍生);备注列注明精度档;衍生坐标不冒充论文报告坐标"),
        (
            "State / Tectonic belt",
            "本管线未单独提取,仅按论文正文检出下填(见补充规则),否则留空,不造",
        ),
        (
            "Ref",
            "第一作者姓氏 (et al./&), 年份;完整溯源键在备注列 KEY: 项(paper_id / figure_id / panel_id,可回溯到 PDF 与图版)",
        ),
        ("分类归一全表", "见同目录 GBDB_上传包/种名归一映射.csv(判定可审计)"),
        (
            "溯源键",
            "备注列 KEY:<paper_id>|<figure_id>|<panel_id> 是该行的稳定标识;人工/AI 阅读的逐格判定"
            "(apply_personal_verdicts.py)按它落账,不依赖会变动的 Excel 行号",
        ),
    ]
    if trunc:
        notes_rows.append(
            (
                "文本池截断",
                "、".join(trunc) + f" 超过 {vf.PAPER_POOL_MAX_CHARS // 10000} 万字符上限,"
                "超出部分的文字未参与核查(其取值不会被标记)",
            )
        )
    ws.write_string(0, 0, "字段", hdr)
    ws.write_string(0, 1, "取值与规则", hdr)
    for ri, (a, b) in enumerate(notes_rows, start=1):
        ws.write_string(ri, 0, a)
        ws.write_string(ri, 1, b, wrapf if len(b) > 80 else None)
    ri = len(notes_rows) + 1
    ws.write_string(ri, 0, "颜色示例:绿")
    ws.write_string(ri, 1, "绿色=取值在本图板自己的文本里", lg)
    ri += 1
    ws.write_string(ri, 0, "颜色示例:浅绿底")
    ws.write_string(ri, 1, "浅绿底=只在论文其他位置找到", lp)
    ri += 1
    ws.write_string(ri, 0, "颜色示例:红")
    ws.write_string(ri, 1, "红色=有误/空缺已修改补上", lr)
    ri += 1
    ws.write_string(ri, 0, "颜色示例:红底")
    ws.write_string(ri, 1, "黑字红底=疑误但无法修正,内容保持原样", lb)
    ri += 1
    ws.write_string(ri, 0, "sheet 时代来源统计")
    ws.write_string(
        ri,
        1,
        f"Ma换算 {stage_src['ma']} / 原文时代文本 {stage_src['chrono_text']} / "
        f"age字段+本行文本补 {stage_src['age_rescue'] + stage_src.get('text_search', 0)} / "
        f"未定时代 {stage_src['undated']}",
    )
    ri += 1
    ws.write_string(ri, 0, "各 sheet 行数")
    pairs = [f"{n}: {len(sheets[n])}" for n in ordered]
    lines = ["; ".join(pairs[i : i + 6]) for i in range(0, len(pairs), 6)]
    ws.write_string(ri, 1, "\n".join(lines), wrapf)
    ws.set_row(ri, 15 * len(lines))
    ws.set_landscape()
    ws.fit_to_pages(1, 0)
    ws.repeat_rows(0)
