"""Map source JSONL records into the 22-column stage-format row model."""

import json
import re

import verify_stage_format as VF

from .constants import _SAME_METHOD_RE, AGE_RE, AUTO_ACCEPT, UNDATED
from .validation import (
    best_link,
    fnum,
    gs_of,
    join_links,
    links_of,
    ma_interval,
    qual_stage_display,
    ref_str,
    s,
    stage_from_ma,
    stage_from_text,
    strip_author_name,
)

# ============================================================
# Pass A:逐行取值 + 时代四层判定 + 文本池收集
# ============================================================


def gate_note(md):
    """验证闸门在备注里的落点:不看 JSON 的人也知道这一行有没有被独立验证放行。"""
    band = str(md.get("emit_band") or "")
    if band == AUTO_ACCEPT:
        return "门控:自动放行"
    if band == "quarantine":
        reasons = (md.get("verification") or {}).get("reasons") or []
        why = "; ".join(str(x) for x in reasons)[:80]
        if why:
            return f"门控:隔离({why})"
        return "门控:隔离"
    if band == "annotate_only":
        return "门控:仅注解(闸门未启用)"
    return "门控:未验证"


def species_from_same_method(md):
    """该行的种名是否出自正则图注解析器(混合填充)。"""
    for key in (
        "matcher_type",
        "extraction_method",
        "species_source",
        "extraction_source",
        "caption_source",
    ):
        if _SAME_METHOD_RE.search(str(md.get(key) or "")):
            return True
    return False


def collect_rows(
    mapping,
    lineage,
    papers,
    stats,
    stage_src,
    *,
    src,
    band,
    auto_accept=AUTO_ACCEPT,
    vf=VF,
):
    rows = []
    with src.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            stats["rows_total"] += 1
            try:
                r = json.loads(line)
            except ValueError:
                stats["parse_error"] += 1
                continue
            md = r.get("metadata", {}) or {}
            pm = r.get("paper_metadata", {}) or {}
            gs = gs_of(md)
            links = links_of(md)
            bl = best_link(links)
            review_reasons = s(md.get("review_reasons"), cap=120)

            # —— 闸门:--band auto_accept 时只出被独立验证放行的行 ——
            # 没有戳记的行不是 auto_accept(fail-closed)。
            if band == auto_accept and str(md.get("emit_band") or "") != auto_accept:
                stats["rows_dropped_not_auto_accept"] += 1
                continue

            # —— 证据池(核查引擎用)。只装 PDF 来源的文字;links 的字段值
            # 是被核查的对象,不进池(verify_stage_format.build_row_text)。——
            row_text = vf.build_row_text(r, md, links, tier="page")
            own_text = vf.build_row_text(r, md, links, tier="own")
            pid = s(r.get("paper_id"), cap=40)
            pidx = papers.setdefault(pid, vf.PaperIndex(pid))
            pidx.add(row_text)

            # —— 时代四层:ma → chrono 文本 → age 字段 → 本行文本时代词 ——
            sheet, note_stage, display_stage = "", "", ""
            stage_from, ma_iv = None, None
            fixes_pre, age_notes = {}, []
            chrono = s(gs.get("chronostratigraphy"), cap=120) or join_links(
                links, "chronostratigraphy"
            )
            age = s(gs.get("age"), cap=120) or join_links(links, "age", cap=120)[:120]
            iv = ma_interval(md, gs, links)
            if iv:
                ma_iv = iv
                sh, gran = stage_from_ma(*iv)
                if sh:
                    sheet, stage_from = sh, "ma"
                    display_stage = sh
                    note_stage = (
                        f"Modified stage由Ma区间{iv[0]:.0f}–{iv[1]:.0f} Ma"
                        "按ICS国际年代表换算" + ("" if gran == "unit" else "(区间跨阶,归入统/系)")
                    )
                    stage_src["ma"] += 1
            if not sheet and chrono:
                st = stage_from_text(chrono)
                if st:
                    sheet, stage_from = st, "chrono"
                    display_stage = qual_stage_display(chrono, st)
                    note_stage = "Modified stage取自原文时代文本" + (
                        "(限定词保留原文)" if display_stage != st else ""
                    )
                    stage_src["chrono_text"] += 1
            if not sheet and age:
                st = stage_from_text(age)
                if st:
                    sheet, stage_from = st, "age"
                    display_stage = qual_stage_display(age, st)
                    fixes_pre[0] = display_stage
                    note_stage = f"补:Modified stage'{display_stage}'(据论文age字段换算)"
                    stage_src["age_rescue"] += 1
                    if not chrono:
                        fixes_pre[1] = age[:80]
                        age_notes.append(f"补:原文时代'{age[:60]}'(据论文age字段)")
            if not sheet and own_text and "text_page_crop" not in review_reasons:
                # 本行文本时代词检测(仅限本图板自己的文本,不用页面级上下文)
                m = AGE_RE.search(own_text)
                if m:
                    ph = m.group(1).strip()
                    st = stage_from_text(ph)
                    if st:
                        sheet, stage_from = st, "age"
                        display_stage = qual_stage_display(ph, st)
                        fixes_pre[0] = display_stage
                        stage_src["text_search"] += 1
                        age_notes.append(
                            f"补:Modified stage'{display_stage}'(据本行文本时代词'{ph[:40]}')"
                        )
                        if not chrono:
                            fixes_pre[1] = ph[:80]
                            age_notes.append(f"补:原文时代'{ph[:60]}'(据本行文本)")
            if not sheet:
                sheet = UNDATED
                stage_src["undated"] += 1
                if not chrono and age and "text_page_crop" not in review_reasons:
                    # 时代词有但映射不到 ICS(如区域阶)→ Original 照抄论文措辞
                    fixes_pre[1] = age[:80]
                    age_notes.append(f"补:原文时代'{age[:60]}'(论文措辞,未换算ICS)")

            # —— 分类单元判定(权威映射仅作标注;核查标准=论文原文) ——
            sp_raw = s(r.get("species"), cap=120)
            sp = strip_author_name(sp_raw)  # 参考库核验行格式:删尾部命名人
            genus_raw = sp_raw.split()[0] if sp_raw else ""
            mv = (mapping.get(genus_raw) or {}) if genus_raw else {}
            gverdict = mv.get("verdict")
            gaccepted = mv.get("accepted") or ""
            bm = (mapping.get(sp_raw) or {}) if sp_raw else {}  # 映射键=提取原文
            sp_verified = bm.get("verdict") == "species_verified"
            if sp_raw and sp != sp_raw:
                stats["author_stripped"] += 1
                notes_extra = f"原鉴定尾部人名已按参考库格式删除({sp_raw})"
            else:
                notes_extra = ""

            lin = lineage.get(genus_raw) or {}
            if lin.get("lineage") not in ("radiolarian", "other"):
                lin2 = lineage.get(gaccepted) or {}
                if lin2:
                    lin = lin2
            fml = s(lin.get("fml"), cap=60) or ""
            odl = s(lin.get("odl"), cap=60) or ""
            for k, v in (("fml", fml), ("odl", odl)):
                if v.upper().startswith("NO_") and v.upper().endswith("_SPECIFIED"):
                    if k == "fml":
                        fml = ""
                    else:
                        odl = ""
            if lin:  # 有谱系记录的列缺失 → "NA"(参考库惯例);无谱系留空
                fml = fml.upper() if fml else "NA"
                odl = odl.upper() if odl else "NA"

            genus_col = ""
            if genus_raw:
                if gverdict in ("exact", "authority", "resolved_radiolarian"):
                    genus_col = s(gaccepted, cap=60) or genus_raw
                else:
                    genus_col = genus_raw  # 保留原词,备注标记判定

            # —— 图号 / 图板标签(判定台账按 KEY 定位,须在备注之前算出)——
            fid = s(r.get("figure_id"), cap=40)
            panel = s(r.get("panel_id"), cap=20) or s(md.get("printed_panel_id"), cap=20)

            notes = [f"ID:{pid}", f"KEY:{pid}|{fid}|{panel}", gate_note(md)]
            if notes_extra:
                notes.append(notes_extra)
            if note_stage:
                notes.append(note_stage)
            notes.extend(age_notes)
            if gverdict == "other_taxon":
                ph = lin.get("phylum") or lin.get("phl") or lin.get("cll") or "其他门类"
                notes.append(f"属名:谱系证实非放射虫({s(ph, cap=30)})")
            elif gverdict == "non_radiolarian_llm":
                notes.append("属名:黑名单判定非放射虫")
            elif gverdict == "kept_original":
                notes.append("属名:权威库未命中,保留原文未上传级")
            elif gverdict in ("exact", "authority", "resolved_radiolarian"):
                notes.append("属名:已解析(PBDB/GBIF)")
            if sp:
                if sp_verified:
                    notes.append(f"种名:已核实(三重确认),规范名 {s(bm.get('accepted'), cap=60)}")
                elif len(sp.split()) >= 2:
                    notes.append("种名:未核实,保留原文")
            else:
                notes.append("无种名(该面板未提取到鉴定文本)")
            gsrc = s(md.get("geo_source"), cap=40)
            prec = {
                "paper_text": "坐标:论文原文坐标",
                "locality_geocode": "坐标:按产地地名解析(衍生)",
                "paper_geocode": "坐标:论文级锚点(衍生,仅到论文精度)",
            }.get(gsrc)
            if prec:
                notes.append(prec)
            nr = md.get("needs_review")
            if nr is True or (isinstance(nr, (list, tuple)) and nr):
                reasons = s(md.get("review_reasons"), cap=60)
                notes.append("待复核" + (f"({reasons})" if reasons else ""))
            for flag, label in (("text_page_crop", "疑文本页误裁"), ("blank", "疑空白图")):
                if flag in review_reasons:
                    notes.append(label)

            # —— 其余列取值 ——
            # 经度/纬度(原文):论文文本提取的坐标(修复此前 coord_source 过滤漏取)
            coord_links = []
            for l in links:
                la, lo_ = fnum(l.get("latitude")), fnum(l.get("longitude"))
                if la is None and lo_ is None:
                    continue
                la = 999.0 if la is None else la
                lo_ = 999.0 if lo_ is None else lo_
                if not (-90 <= la <= 90 and -180 <= lo_ <= 180):
                    continue
                if la == 0 and lo_ == 0:
                    continue  # (0,0) 几乎必为解析噪声
                coord_links.append(l)
            txt_lon = join_links(coord_links, "longitude", cap=60)
            txt_lat = join_links(coord_links, "latitude", cap=60)
            if txt_lon:
                fixes_pre[8] = txt_lon
            if txt_lat:
                fixes_pre[9] = txt_lat
            if txt_lon or txt_lat:
                stats["paper_coord_rows"] += 1

            lon = fnum(md.get("geo_lon"))
            lat = fnum(md.get("geo_lat"))
            loc = s(gs.get("locality"), cap=120) or s(bl.get("locality") if bl else "", cap=120)
            stitle = s(bl.get("section_title") if bl else "", cap=120)
            section = loc or ("" if stitle.startswith(("panel:", "paper")) else stitle)
            sample = join_links(links, "sample_id", cap=60) or join_links(
                links, "sample_code", cap=60
            )
            fm = s(gs.get("formation"), cap=120) or s(bl.get("formation") if bl else "", cap=120)
            grp = s(gs.get("group"), cap=60) or s(bl.get("group") if bl else "", cap=60)
            mbr = s(gs.get("member"), cap=60) or s(bl.get("member") if bl else "", cap=60)
            formation = ", ".join(x for x in (grp, fm, mbr) if x)
            lith = s(gs.get("lithology"), cap=120) or join_links(links, "lithology", cap=120)
            bioz = s(gs.get("biozone"), cap=150) or join_links(links, "biozone", cap=150)
            fn_md = s(md.get("figure_number"), cap=20)
            mfig = re.search(r"_p(\d+)_(\d+)$", fid)
            if re.match(r"^\d+(\.\d+)?$", fn_md):
                fig_no = fn_md
            elif mfig:
                fig_no = mfig.group(2)  # od_fig_<pid>_p003_03 → 图 3
            else:
                fig_no = re.sub(r"^od_fig_[0-9a-f]+_", "", fid) or fid
            figure = f"fig. {fig_no}" + (f", panel {panel}" if panel else "")

            row = [
                display_stage,
                chrono,
                bioz,
                ref_str(pm),
                s(gs.get("country"), cap=80) or join_links(links, "country", cap=80),
                "",  # State 管线未单独提取,不造
                section,
                sample,
                "",  # 8 经度(原文) 由 fixes_pre 写入
                "",  # 9 纬度(原文)
                lon if lon is not None else "",
                lat if lat is not None else "",
                lith,
                formation,
                "",  # Tectonic belt 管线未提取,不造
                sp,
                strip_author_name(s(bm.get("accepted"), cap=120)) if sp_verified else "",
                genus_col,
                fml,
                odl,
                figure,
                "; ".join(n for n in notes if n),
            ]
            rows.append(
                {
                    "sheet": sheet,
                    "row": row,
                    "pid": pid,
                    "key": f"KEY:{pid}|{fid}|{panel}",
                    "sp": sp,
                    "genus_raw": genus_raw,
                    "title_full": s(pm.get("title"), cap=200),
                    "year": s(pm.get("year"), cap=10),
                    "chrono": chrono,
                    "stage_from": stage_from,
                    "ma_iv": ma_iv,
                    "bioz": bioz,
                    "country": row[4],
                    "section": section,
                    "sample": sample,
                    "lith": lith,
                    "formation": formation,
                    "fml": fml,
                    "odl": odl,
                    "ref": row[3],
                    "text_page_crop": "text_page_crop" in review_reasons,
                    "row_text": row_text,
                    "own_text": own_text,
                    "fixes_pre": fixes_pre,
                    "caption": str(r.get("caption_text") or r.get("caption_snippet") or "")[:8000],
                    "panel_label": panel,
                    "species_same_method": species_from_same_method(md),
                }
            )
            if sp:
                stats["species_filled"] += 1
    return rows
