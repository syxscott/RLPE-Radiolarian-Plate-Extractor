"""前端修复回归测试（2026-10-24 审查修复）。

背景：2026-10-24 对 ``web/``（Web 三件套）、``src/rlpe/gui/``（PySide6
桌面端）以及 SPA 依赖的 ``src/rlpe/api/app.py`` 契约做了一轮只读缺陷
审查，确诊 15 条（P2×5 + P3×10），全部修复。

根因回顾：

1. **F1** —— ``_flip_image_verified_in_cache`` 期望 ``job["result"]`` 是
   ``{"panels": [...]}`` 字典，而所有生产写入点存的都是**行列表**，
   ``isinstance(result, dict)`` 恒 False → image_verified 翻转永远空转。
   旧测试夹具恰好用了字典形状，测试全绿但功能已死。
2. **F2** —— ``image_preview`` 按 ``[x, y, w, h]`` 解包 bbox，而数据集
   标准（F4 起 ``pipeline.normalize_bbox`` / schema 声明 / B6 的
   ``bbox_semantics="corners"``）是角点 ``[x1, y1, x2, y2]``。
3. **F3** —— 服务端的 ``queued_timeout`` 状态（并发槽超时）在前端零
   覆盖：无标签、无删除按钮、筛选器没有该档。
4. **F4** —— GUI「标记已核实」用 ``items[0]`` 而非列 0 项读取行 dict
   （2026-10-22 defect 4 在 ``_on_row_selected`` 修了同一问题，这里漏改）。
5. **F5** —— ``load_recent_jobs_from_disk`` 无在飞行保护，二次调用覆盖
   ``_disk_scan_worker`` 强引用 → 运行中的 QThread 被 GC 销毁 → 进程
   abort（0xC0000409，正是 defect 2/15 防御的事故类）。
6. **F6-F15** —— P3 批次：筛选条缺 legacy/unknown 桶、导出过滤参数的
   逗号/上限/状态筛选近似性、论文级数据卡片取错 job、损坏的 SVG path
   数据、process-btn fallback 的 pane 切换类名错误、PipelineWorker 无
   deleteLater、「永久删除」破坏 ``len(_jobs)==rowCount()`` 不变量、
   批量导出对话框的 ``count="?"`` 占位符、``plate_id`` 未转义、
   ``/results`` docstring 声称了不存在的排序。

断言尽量落在**行为**上（API 端点响应、纯函数输出）；无法脱离浏览器 /
Qt 单独验证的部分退化为源码守卫（``*_source_guard``）。
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

from tests._source_helpers import gui_module_source

REPO = Path(__file__).resolve().parents[1]
WEB_HTML = REPO / "web" / "index.html"
WEB_JS = REPO / "web" / "js" / "app.js"
API_RESULTS = REPO / "src" / "rlpe" / "api" / "routers" / "results.py"
GUI_PREVIEW = REPO / "src" / "rlpe" / "gui" / "image_preview.py"
GUI_RESULTS = REPO / "src" / "rlpe" / "gui" / "results_tab.py"
GUI_JOBS = REPO / "src" / "rlpe" / "gui" / "jobs_tab.py"
GUI_RUN = REPO / "src" / "rlpe" / "gui" / "run_tab.py"
GUI_MAIN = REPO / "src" / "rlpe" / "gui" / "main_window.py"


def _read(path: Path) -> str:
    if path.name in {"results_tab.py", "jobs_tab.py", "run_tab.py", "main_window.py"}:
        return gui_module_source(path.name)
    return path.read_text(encoding="utf-8")


# ======================================================================
# F1 — image_verified 翻转必须作用在生产形状（行列表）上
# ======================================================================
class TestFlipImageVerifiedListShape:
    """POST /review/correction 后 /results 必须反映翻转结果。"""

    @pytest.fixture()
    def client(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        monkeypatch.setenv("RLPE_API_TEST_TMP", str(tmp_path))
        from fastapi.testclient import TestClient

        from rlpe.api.app import app

        return TestClient(app)

    def _seed_list_shaped_job(self) -> None:
        """以生产形状（行列表，见 _run_job 的 entry["result"]=normalized_rows）
        填充 RESULT_CACHE。"""
        from rlpe.api import app as _app

        _app.RESULT_CACHE.clear()
        _app.RESULT_CACHE["job_list_1"] = {
            "status": "done",
            "result": [
                {
                    "paper_id": "paperL",
                    "figure_id": "figL",
                    "panel_id": "1",
                    "panel_path": "/jobs/job_list_1/files/work/panels/panel_01.png",
                    "species": "Test species",
                    "confidence": 0.9,
                    "metadata": {"image_verified": False},
                },
            ],
        }

    def test_correction_flips_list_shaped_cache(self, client) -> None:
        self._seed_list_shaped_job()
        resp = client.post(
            "/review/correction",
            json={
                "paper_id": "paperL",
                "figure_id": "figL",
                "panel_path": "/jobs/job_list_1/files/work/panels/panel_01.png",
                "image_verified": True,
            },
        )
        assert resp.status_code == 200, resp.text
        # 翻转必须真正落在内存缓存上 —— 修复前这里恒为 False。
        from rlpe.api import app as _app

        row = _app.RESULT_CACHE["job_list_1"]["result"][0]
        assert row["metadata"]["image_verified"] is True

    def test_results_endpoint_reflects_the_flip(self, client) -> None:
        self._seed_list_shaped_job()
        resp = client.post(
            "/review/correction",
            json={
                "paper_id": "paperL",
                "figure_id": "figL",
                "panel_path": "/jobs/job_list_1/files/work/panels/panel_01.png",
                "image_verified": True,
            },
        )
        assert resp.status_code == 200
        rows = client.get("/results").json()
        hits = [r for r in rows if r.get("paper_id") == "paperL"]
        assert hits, "种子任务必须出现在 /results 里"
        assert hits[0]["metadata"].get("image_verified") is True


# ======================================================================
# F2 — bbox 角点语义（tooltip 纯函数 + overlay 源守卫）
# ======================================================================
class TestBboxCornerSemantics:
    def test_bbox_tooltip_derives_wh_from_corners(self) -> None:
        """_bbox_tooltip 把 [x1,y1,x2,y2] 换算成 宽=x2-x1 / 高=y2-y1。

        纯函数路径：不实例化任何 QWidget（本函数只做字符串拼装），
        因此在 PySide6 6.11 + 3.11 SIGSEGV 组合上也可以运行。
        断言语言无关：修复后 tooltip 只应包含 100/200/300（旧实现
        会把角点 400/500 渲染成宽/高）。
        """
        from rlpe.gui.image_preview import _bbox_tooltip

        tip = _bbox_tooltip(
            {
                "bbox": [100, 200, 400, 500],  # 角点 → w=300, h=300
                "species": "Amphymenium murrayi",
                "confidence": 0.85,
            }
        )
        assert "100" in tip and "200" in tip and "300" in tip
        assert "400" not in tip, "旧实现把第二角点 x2=400 当宽渲染"
        assert "500" not in tip, "旧实现把第二角点 y2=500 当高渲染"

    def test_overlay_unpacks_corners_source_guard(self) -> None:
        from rlpe.gui.image_preview import ImagePreviewWidget

        src = inspect.getsource(ImagePreviewWidget._overlay_bboxes)
        assert "x1, y1, x2, y2 = coords" in src, (
            "_overlay_bboxes 必须按角点 [x1,y1,x2,y2] 解包（数据集标准，"
            "见 pipeline.normalize_bbox 与 PanelRecord.bbox 描述）"
        )
        assert "rect_item = QGraphicsRectItem(x1, y1, w, h)" in src
        assert "float(x2) - float(x1)" in src, "宽必须由 x2-x1 推导"
        # 只禁“活代码”里的 xywh 解包（注释里引用旧代码不受限）。
        assert re.search(r"^\s*x, y, w, h = coords", src, re.MULTILINE) is None, (
            "不允许再出现 xywh 解包"
        )

    def test_set_bboxes_docstring_documents_corners_source_guard(self) -> None:
        src = _read(GUI_PREVIEW)
        assert "(x1, y1, x2, y2) CORNER" in src


# ======================================================================
# F3 — Web 对 queued_timeout 状态的覆盖
# ======================================================================
class TestQueuedTimeoutCoverage:
    def test_status_label_covers_queued_timeout_source_guard(self) -> None:
        js = _read(WEB_JS)
        assert "'queued_timeout': '排队超时'" in js, (
            "getStatusLabel 必须给 queued_timeout 一个中文标签"
        )

    def test_delete_button_offered_for_queued_timeout_source_guard(self) -> None:
        js = _read(WEB_JS)
        m = re.search(r"job\.status === 'done'.*?data-action=\"delete\"", js, re.DOTALL)
        assert m is not None, "任务卡必须保留删除按钮分支"
        assert "queued_timeout" in m.group(0), "queued_timeout 是终态任务，删除按钮条件必须包含它"

    def test_job_filter_has_queued_timeout_option_source_guard(self) -> None:
        html = _read(WEB_HTML)
        assert '<option value="queued_timeout">排队超时</option>' in html


# ======================================================================
# F4 — _flip_image_verified 必须读列 0 项
# ======================================================================
class TestFlipVerifiedColumnZero:
    def test_flip_reads_column_zero_item_source_guard(self) -> None:
        src = _read(GUI_RESULTS)
        m = re.search(r"def _flip_image_verified.*?row = ", src, re.DOTALL)
        assert m is not None
        body = m.group(0)
        assert "next((i for i in items if i.column() == 0), items[0])" in body, (
            "行 dict 只存在列 0 的 item 上（_do_refresh_view 仅在 c_idx==0 "
            "setData），selectedItems() 不保证列序 —— 必须显式挑列 0"
        )


# ======================================================================
# F5 — 磁盘扫描的在飞行保护
# ======================================================================
class TestDiskScanInFlightGuard:
    def test_scan_reentry_guard_source_guard(self) -> None:
        src = _read(GUI_JOBS)
        m = re.search(r"def load_recent_jobs_from_disk.*?pending: list", src, re.DOTALL)
        assert m is not None
        guard = m.group(0)
        assert "existing.isRunning()" in guard, (
            "上一个 _DiskScanWorker 还在运行时必须短路返回，"
            "覆盖 self._disk_scan_worker 会丢掉运行中线程的唯一 Python 引用"
        )
        assert "skipping the re-scan request" in guard


# ======================================================================
# F6 — 筛选条补 legacy / unknown 桶
# ======================================================================
class TestStatusFilterBuckets:
    def test_counts_and_buttons_cover_legacy_unknown_source_guard(self) -> None:
        js = _read(WEB_JS)
        counts_block = re.search(r"const counts = \{.*?\};", js, re.DOTALL)
        assert counts_block is not None
        assert "legacy: 0" in counts_block.group(0)
        assert "unknown: 0" in counts_block.group(0)
        buttons_block = re.search(r"const buttons = \[.*?\];", js, re.DOTALL)
        assert buttons_block is not None
        assert "['legacy'" in buttons_block.group(0)
        assert "['unknown'" in buttons_block.group(0)


# ======================================================================
# F7 — 导出过滤参数的逗号/上限/状态筛选近似性
# ======================================================================
class TestExportFilterSafety:
    def test_safe_filter_list_used_source_guard(self) -> None:
        js = _read(WEB_JS)
        assert "_safeFilterList" in js, "导出前必须过滤含逗号的值"
        assert "includes(',')" in js
        assert "_MAX_EXPORT_FILTER_ITEMS = 1000" in js, (
            "列表过滤参数必须对齐服务端 _split_csv 的 max_items=1000"
        )
        # species / panel_ids 都要走安全化；paper_id 是哈希，无需处理
        # 2026-12-14: c5d673a 把这两处赋值改成了三目（空白物种/标签直接
        # 给空列表），原来的整行字面量断言因此失效。改为断言"该列表确实
        # 经过 _safeFilterList"，和三目写法兼容。
        assert re.search(r"speciesList = [^;]*_safeFilterList\(", js, re.DOTALL)
        assert re.search(r"panelIds = [^;]*_safeFilterList\(", js, re.DOTALL)
        assert "speciesList = [...new Set(jobRows.map(r => r.species)" not in js

    def test_status_filter_approximation_warning_source_guard(self) -> None:
        js = _read(WEB_JS)
        assert "来源筛选不参与导出" in js, (
            "statusFilter 没有服务端参数，导出为近似结果时必须告知用户"
        )


# ======================================================================
# F8 — 论文级数据卡片按可见行的 job 集合取数
# ======================================================================
class TestPaperViewsJobSet:
    def test_paper_views_use_visible_job_set_source_guard(self) -> None:
        js = _read(WEB_JS)
        m = re.search(r"function updatePaperViews\(\) \{.*?\n\}", js, re.DOTALL)
        assert m is not None
        body = m.group(0)
        assert "resultsTableState.job_id" not in body, (
            "resultsTableState.job_id 从未被赋值 —— 不得再用它选 job"
        )
        assert "getFilteredResults()" in body, (
            "论文级数据卡片必须按当前可见（筛选后）的行取 job 集合"
        )


# ======================================================================
# F9 — SVG path 数据修复
# ======================================================================
class TestSvgPathData:
    @pytest.mark.parametrize(("path", "label"), [(WEB_JS, "app.js"), (WEB_HTML, "index.html")])
    def test_no_corrupted_bar_chart_axis_source_guard(self, path: Path, label: str) -> None:
        src = _read(path)
        assert 'd="LLM 3v18h18"' not in src, f"{label}: 非法 SVG 命令 'LLM'"
        # M21 3v18h18 在 24x24 viewBox 里画出 x=39（越界裁切）——统一为
        # lucide bar-chart 的正确轴 M3 3v18h18。
        assert 'd="M21 3v18h18"' not in src
        assert 'd="M3 3v18h18"' in src


# ======================================================================
# F10 — process-btn fallback 的 pane 切换用 active 类
# ======================================================================
class TestProcessBtnFallback:
    def test_fallback_uses_active_class_source_guard(self) -> None:
        js = _read(WEB_JS)
        m = re.search(
            r"const jobsPane = document\.getElementById\('jobs-tab'\);.*?\n            \}",
            js,
            re.DOTALL,
        )
        assert m is not None, "process-btn 必须保留 jobsPane fallback 分支"
        body = m.group(0)
        assert "classList.add('active')" in body, (
            "pane 显隐由 .tab-pane.active 控制（style.css），fallback 不得"
            "再用 hidden 类切换（那会让所有 pane 同时不可见）"
        )
        assert "classList.add('hidden')" not in body


# ======================================================================
# F11 — PipelineWorker 完成后释放
# ======================================================================
class TestPipelineWorkerRelease:
    def test_thread_done_deleteLaters_stopped_worker_source_guard(self) -> None:
        src = _read(GUI_RUN)
        m = re.search(r"def _on_thread_done.*?(?=\n    def |\n    # ---|\Z)", src, re.DOTALL)
        assert m is not None
        body = m.group(0)
        assert "worker.deleteLater()" in body, (
            "每个完成的 PipelineWorker 必须 deleteLater —— 否则一次会话跑 "
            "N 个任务就在 RunTab 下积累 N 个 QThread 子对象"
        )
        assert "if not worker.isRunning():" in body, (
            "deleteLater 只允许作用在已停止的线程上（对运行中的线程调用正是 0xC0000409 abort 场景）"
        )


# ======================================================================
# F12 — 永久删除后的 _jobs / 表格不变量
# ======================================================================
class TestDeletePermanentlyInvariant:
    def test_unresolved_jobs_leave_dict_source_guard(self) -> None:
        src = _read(GUI_JOBS)
        assert "(*deleted_jids, *unresolved_jids)" in src, (
            "setRowCount(0) 清光表格后，unresolved 的 job 也必须离开 "
            "_jobs —— 否则 len(_jobs)==rowCount() 不变量破裂，摘要计数"
            "包含不可见行"
        )


# ======================================================================
# F13 — 批量导出成功对话框携带真实行数
# ======================================================================
class TestBatchExportCount:
    def test_finished_ok_carries_row_count_source_guard(self) -> None:
        src = _read(GUI_MAIN)
        assert "finished_ok = Signal(str, int)" in src, "finished_ok 必须携带 (path, row_count)"
        assert "self.finished_ok.emit(self._out_path, len(all_rows))" in src
        # 禁的是 format 调用里的 '?' 占位（注释里引用旧代码不受限）。
        assert 'format(count="?"' not in src, "不得再用 '?' 占位符格式化"
        assert 'count=f"{row_count:,}"' in src


# ======================================================================
# F14 — plate_id 转义
# ======================================================================
class TestPlateIdEscaped:
    def test_plate_id_is_escaped_source_guard(self) -> None:
        src = _read(GUI_RESULTS)
        assert "plate={html_escape(str(plate_id))}" in src, (
            "地质块的其余字段都过 html_escape，plate_id 不得例外"
        )
        assert "plate={plate_id}" not in src


# ======================================================================
# F15 — /results docstring 与实现对齐
# ======================================================================
class TestResultsDocstringHonesty:
    def test_docstring_no_false_sort_claim_source_guard(self) -> None:
        src = _read(API_RESULTS)
        m = re.search(
            r'@router\.get\("/results"\)\ndef get_results\(.*?\n    """.*?"""',
            src,
            re.DOTALL,
        )
        assert m is not None, "必须能定位 get_results 的 docstring"
        docstring = m.group(0)
        assert "ordered by ``(job_id, paper_id, figure_id, panel_id)``" not in docstring, (
            "实现按 RESULT_CACHE 插入序遍历 —— docstring 不得声称不存在的排序"
        )
        assert "INSERTION order" in docstring, "docstring 必须如实描述插入序及其分页稳定性前提"
