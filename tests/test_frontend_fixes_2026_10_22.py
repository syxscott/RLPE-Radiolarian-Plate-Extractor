"""前端修复回归测试（2026-10-22 审查修复）。

背景：2026-10-22 对 ``web/``（Web 三件套）与 ``src/rlpe/gui/``（PySide6 桌面端）
做了一次只读缺陷审查，确诊 90 条缺陷。根因集中在三处：

1. **CSP 双写且过严** —— ``web/index.html`` 的 meta 与 ``src/rlpe/api/app.py``
   的响应头各写一份，取交集后把内联 ``onclick`` / ``style="..."`` 全部拦死，
   同时 ``connect-src 'self'`` 把前端写死的跨源 API 基址也拦死。
2. **API 基址与鉴权缺失** —— 前端写死 ``http://localhost:8000``，且配了
   ``RLPE_API_KEY`` 后没有任何发送该 key 的机制。
3. **CORS / 导出 / 过滤口径漂移** —— ``allow_methods`` 漏 DELETE、
   导出搜索字段与前端 ``filterRows`` 不一致、``panel_id_source`` 分类口径
   与后端实际产出脱节。

本文件把这些**根因**钉成回归守卫。断言尽量落在**行为**上（HTTP 响应头、
预检结果、状态码），只有无法脱离浏览器/Qt 单独验证的部分才退化为源码守卫。

命名约定：``*_source_guard`` 结尾的用例只读源码、不实例化 Qt 控件，
因此在 (PySide6>=6.11 + Python>=3.11) 这个 SIGSEGV 组合下仍会被 conftest 放行。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WEB_HTML = REPO / "web" / "index.html"
WEB_JS = REPO / "web" / "js" / "app.js"
WEB_CSS = REPO / "web" / "css" / "style.css"
API_JOBS = REPO / "src" / "rlpe" / "api" / "routers" / "jobs.py"
API_SECURITY = REPO / "src" / "rlpe" / "api" / "security.py"
GUI = REPO / "src" / "rlpe" / "gui"


class TestTestSuiteSandboxing:
    """测试套件必须与真实数据目录完全隔离。

    事故记录（2026-10-22）：``rlpe.api.app`` 在**导入期**读
    ``RLPE_API_TEST_TMP`` 来切换 ``WORK_DIR`` / ``UPLOAD_DIR``。
    ``tests/test_api_app.py`` 把它放在 *fixture* 里设置 —— 那是
    ``rlpe.api.app`` 已被其它测试模块导入**之后**，redirect 根本没生效，
    ``WORK_DIR`` 仍指向真实的 ``service_work/``。
    ``tests/test_audit_2026_08_01_api_app.py:300`` 的
    ``client.delete("/results")`` 于是把每个 job 的
    ``output/manifests/matches.jsonl`` 写空（该端点刻意这么写，好让重启后
    不再复活这些行），一次测试就把运维的真实结果清成了 0。

    ``tests/conftest.py`` 现在在 **conftest 导入期**（pytest 收集任何测试
    模块之前）设置该变量，本组用例守住这个前提。
    """

    def test_conftest_sets_sandbox_env_before_any_import(self) -> None:
        conftest = (REPO / "tests" / "conftest.py").read_text(encoding="utf-8")
        assert "RLPE_API_TEST_TMP" in conftest, (
            "tests/conftest.py 必须在导入期设置 RLPE_API_TEST_TMP"
        )
        lines = conftest.splitlines()
        assign_idx = None
        for i, line in enumerate(lines):
            if 'os.environ["RLPE_API_TEST_TMP"]' in line and "=" in line:
                assign_idx = i
                break
        assert assign_idx is not None, (
            'tests/conftest.py 必须有 os.environ["RLPE_API_TEST_TMP"] = ... 赋值'
        )
        # 必须落在模块层：赋值之前不能出现任何函数/Fixture 定义
        first_def = next(
            (i for i, line in enumerate(lines) if line.lstrip().startswith(("def ", "class "))),
            len(lines),
        )
        assert assign_idx < first_def, (
            f"RLPE_API_TEST_TMP 的赋值在第 {assign_idx + 1} 行，"
            f"但第 {first_def + 1} 行已经进入函数/类定义 —— "
            "它必须写在模块层，才能抢在 rlpe.api.app 被导入之前生效"
        )

    def test_api_work_dir_is_not_the_real_project_dir(self) -> None:
        from rlpe.api import app as api_app

        work = Path(api_app.WORK_DIR).resolve()
        real = (REPO / "service_work").resolve()
        assert work != real, (
            f"测试进程里的 WORK_DIR 指向真实数据目录 {work} —— "
            "app.py 在导入期读 RLPE_API_TEST_TMP，测试会写坏运维的数据"
        )
        assert real not in work.parents, f"WORK_DIR {work} 位于真实数据目录 {real} 之内"

    def test_api_upload_dir_is_not_the_real_project_dir(self) -> None:
        from rlpe.api import app as api_app

        uploads = Path(api_app.UPLOAD_DIR).resolve()
        assert uploads != (REPO / "uploads").resolve(), (
            f"测试进程里的 UPLOAD_DIR 指向真实上传目录 {uploads}"
        )

    def test_no_test_reloads_the_api_module_without_the_sandbox(self) -> None:
        """任何 ``importlib.reload(rlpe.api.app)`` 都必须先把沙箱变量设好。

        事故记录（2026-10-22 的第二颗地雷）：``rlpe.api.app`` 在**导入期**
        读 ``RLPE_API_TEST_TMP``。``importlib.reload()`` 会**重新执行**那段
        导入期代码，所以「reload 时变量没设上」就等于「把 ``WORK_DIR`` 指回
        真实的 ``service_work/``」，而且 reload 之后模块会一直保持那个状态
        —— 后面所有测试都写到运维的真实数据上。

        ``tests/test_audit_2026_07_31_batch5.py`` 曾经就有一处
        ``monkeypatch.delenv(...)`` + reload，正好命中这条路径。
        """
        offenders: list[str] = []
        own_name = Path(__file__).name
        for path in sorted((REPO / "tests").glob("test_*.py")):
            if path.name == own_name:
                # 这个守卫自己在注释里讨论 reload()，跳过自己。
                continue
            src = path.read_text(encoding="utf-8", errors="replace")
            if "importlib.reload" not in src:
                continue
            # 只针对「reload 的确实是 rlpe.api.app」的情形：先找出别名。
            aliases = set(re.findall(r"import\s+rlpe\.api\.app\s+as\s+(\w+)", src))
            if not aliases:
                continue
            lines = src.splitlines()
            for i, line in enumerate(lines):
                m = re.search(r"importlib\.reload\(\s*(\w+)\s*\)", line)
                if not m or m.group(1) not in aliases:
                    continue
                window_lines = lines[max(0, i - 40) : i + 1]
                # 去掉注释文本，免得说明文字里的 delenv 造成误报。
                code = "\n".join(ln.split("#", 1)[0] for ln in window_lines)
                if "RLPE_API_TEST_TMP" not in code:
                    offenders.append(f"{path.name}:{i + 1}")
                elif re.search(r"delenv\s*\(", code):
                    offenders.append(f"{path.name}:{i + 1} (delenv)")
        assert not offenders, (
            f"这些位置在没有沙箱变量的情况下 reload 了 rlpe.api.app：{offenders} —— "
            "reload 会把 WORK_DIR 指回真实数据目录并保持到会话结束"
        )


# ---------------------------------------------------------------------------
# Part 1 — 行为断言：FastAPI 真实响应
# ---------------------------------------------------------------------------
fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
pytest.importorskip("pydantic")

from fastapi.testclient import TestClient  # noqa: E402

from rlpe.api.app import app  # noqa: E402


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    monkeypatch.setenv("RLPE_API_TEST_TMP", str(tmp_path))
    return TestClient(app)


def _csp_directives(value: str) -> dict[str, str]:
    """把 CSP 头拆成 {directive: value} 字典。"""
    out: dict[str, str] = {}
    for chunk in value.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split(None, 1)
        out[parts[0].lower()] = parts[1].strip() if len(parts) > 1 else ""
    return out


class TestContentSecurityPolicy:
    """CSP 必须是一份**显式**策略，且 meta 与响应头方向一致。"""

    def test_response_header_csp_is_explicit(self, client: TestClient) -> None:
        r = client.get("/")
        assert r.status_code == 200
        csp = r.headers.get("Content-Security-Policy")
        assert csp, "服务端必须下发 Content-Security-Policy 响应头"
        directives = _csp_directives(csp)
        # 旧实现只有 `default-src 'self'`，会把 style-src / script-src 一起兜底掉。
        assert "script-src" in directives, f"CSP 必须显式声明 script-src：{csp}"
        assert "style-src" in directives, f"CSP 必须显式声明 style-src：{csp}"
        assert "connect-src" in directives, f"CSP 必须显式声明 connect-src：{csp}"

    def test_response_header_script_src_has_no_unsafe_inline(self, client: TestClient) -> None:
        csp = client.get("/").headers.get("Content-Security-Policy", "")
        directives = _csp_directives(csp)
        # 'unsafe-inline' 会让所有内联事件属性重新生效，掩盖「内联 onclick 被拦」
        # 这类缺陷。脚本必须保持严格。
        assert "unsafe-inline" not in directives.get("script-src", ""), (
            f"script-src 不得含 'unsafe-inline'（内联 onclick 会复活）：{csp}"
        )

    def test_response_header_style_src_allows_inline_styles(self, client: TestClient) -> None:
        csp = client.get("/").headers.get("Content-Security-Policy", "")
        directives = _csp_directives(csp)
        assert "unsafe-inline" in directives.get("style-src", ""), (
            f"style-src 必须保留 'unsafe-inline'，否则所有内联 style 静默失效：{csp}"
        )

    def test_connect_src_allows_user_configured_api_origin(self, client: TestClient) -> None:
        """用户在「设置 → API 基础地址」里填的任意 http(s) 地址不得被 CSP 挡死。"""
        csp = client.get("/").headers.get("Content-Security-Policy", "")
        connect = _csp_directives(csp).get("connect-src", "")
        assert "http:" in connect and "https:" in connect, (
            f"connect-src 必须放行 http:/https:（用户自填 API 基址）：{csp}"
        )

    def test_frame_ancestors_only_in_header(self, client: TestClient) -> None:
        """frame-ancestors 只在响应头里有效；meta 里写了会被忽略。"""
        csp = client.get("/").headers.get("Content-Security-Policy", "")
        assert "frame-ancestors" in _csp_directives(csp), "响应头应带 frame-ancestors"
        html = WEB_HTML.read_text(encoding="utf-8")
        meta = re.search(r'<meta[^>]+http-equiv=["\']Content-Security-Policy["\'][^>]*>', html)
        assert meta, "index.html 必须保留 CSP <meta> 标签"
        assert "frame-ancestors" not in meta.group(0), (
            "meta 里的 frame-ancestors 会被浏览器忽略（无效指令），应从 meta 移除"
        )


class TestCorsPreflight:
    """CORS 必须覆盖后端真实存在的所有方法与请求头。"""

    def _preflight(self, client: TestClient, method: str) -> object:
        return client.options(
            "/results",
            headers={
                "Origin": "http://127.0.0.1:8000",
                "Access-Control-Request-Method": method,
                "Access-Control-Request-Headers": "content-type,x-api-key",
            },
        )

    @pytest.mark.parametrize("method", ["GET", "POST", "DELETE", "PUT", "PATCH"])
    def test_preflight_allows_every_backend_method(self, client: TestClient, method: str) -> None:
        r = self._preflight(client, method)
        assert r.status_code == 200, f"预检 {method} 被拒（status={r.status_code}）"
        allow = r.headers.get("Access-Control-Allow-Methods", "")
        assert method in allow, f"allow_methods 未包含 {method}: {allow!r}"

    def test_preflight_allows_x_api_key_header(self, client: TestClient) -> None:
        r = self._preflight(client, "POST")
        allow = r.headers.get("Access-Control-Allow-Headers", "")
        assert "X-API-Key" in allow, f"allow_headers 未包含 X-API-Key: {allow!r}"


class TestPaleodbEndpointSsrf:
    """PBDB 接口地址与 GROBID 地址必须受**同一套** SSRF 守卫。

    项目的既定策略（见 ``_validate_outbound_url`` 的 docstring）是：
    永远拒绝非 http(s) scheme、URL 内嵌凭据、以及解析到
    link-local / unspecified / multicast / reserved 的地址
    （云元数据地址 169.254.169.254 是经典绕过）；回环与 RFC1918
    **默认放行**（GROBID 是本地服务，表单里就预填 ``http://localhost:8070``），
    可用 ``RLPE_STRICT_GROBID_SSRF=1`` 收紧。

    因此本组用例断言的是**两个字段的裁决必须一致**（缺陷本身是
    "PBDB 完全无校验"），而不是钉死某一套具体地址策略。
    """

    _URLS = (
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:8080/",
        "http://localhost/",
        "http://10.0.0.5/",
        "http://192.168.1.1/",
        "file:///etc/passwd",
        "http://user:pw@example.invalid/x",
        "https://paleobiodb.org/data1.2",
    )

    @staticmethod
    def _verdict(field: str, url: str) -> bool:
        """返回 True 表示该 URL 被接受。"""
        from rlpe.api.app import JobOptions

        try:
            JobOptions(**{field: url})
        except Exception:
            return False
        return True

    @pytest.mark.parametrize("url", _URLS)
    def test_paleodb_guard_matches_grobid_guard(self, url: str) -> None:
        assert self._verdict("paleodb_endpoint", url) == self._verdict("grobid_url", url), (
            f"{url!r}: paleodb_endpoint 与 grobid_url 的裁决不一致 —— "
            "PBDB 端点必须复用同一个 SSRF 守卫"
        )

    def test_cloud_metadata_address_is_rejected(self) -> None:
        assert not self._verdict("paleodb_endpoint", "http://169.254.169.254/latest/meta-data/"), (
            "云元数据地址必须被拒绝（PBDB 端点由调用方提供，服务端会替其发起 GET）"
        )

    def test_non_http_scheme_is_rejected(self) -> None:
        assert not self._verdict("paleodb_endpoint", "file:///etc/passwd")
        assert not self._verdict("paleodb_endpoint", "gopher://example.invalid/")

    def test_public_endpoint_is_accepted(self) -> None:
        from rlpe.api.app import JobOptions

        opts = JobOptions(paleodb_endpoint="https://paleobiodb.org/data1.2")
        assert opts.paleodb_endpoint == "https://paleobiodb.org/data1.2"


class TestProviderCreateRequiresApiKey:
    """新建预设时缺 api_key 必须 400，不能 500。"""

    def test_create_provider_without_api_key_returns_400(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("RLPE_API_TEST_TMP", "/tmp")
        r = client.post(
            "/system/llm-providers",
            json={"name": "no-key-provider", "base_url": "https://example.invalid/anthropic"},
        )
        assert r.status_code == 400, (
            f"新建预设缺 api_key 应返回 400，实际 {r.status_code}：{r.text[:200]}"
        )
        assert "internal server error" not in r.text.lower()


class TestExportSearchMatchesFrontend:
    """导出必须与前端 filterRows 搜同一套字段（否则「看得见却导不出」）。"""

    def test_export_filter_includes_caption_snippet_source_guard(self) -> None:
        src = API_JOBS.read_text(encoding="utf-8")
        m = re.search(r"def export_job_xlsx\(.*?(?=\n    @router\.|\ndef |\n@router\.)", src, re.S)
        assert m, "找不到 export_job_xlsx 定义"
        body = m.group(0)
        assert "caption_snippet" in body, (
            "export_job_xlsx 的过滤必须搜 caption_snippet —— "
            "前端 filterRows 搜它而后端不搜，会导致「表格有行、导出 0 行」"
        )


# ---------------------------------------------------------------------------
# Part 2 — Web 前端源码守卫
# ---------------------------------------------------------------------------
class TestWebNoInlineHandlers:
    """CSP 拦死内联事件属性，因此页面上不允许再出现内联 onclick。"""

    def test_index_html_has_no_inline_event_handlers_source_guard(self) -> None:
        html = WEB_HTML.read_text(encoding="utf-8")
        offenders = re.findall(r"<[^>]+\son(click|change|submit|input|load)\s*=", html)
        assert not offenders, (
            f"index.html 仍有内联事件属性 {offenders} —— "
            "script-src 'self' 会拦死它们（按钮点了没反应）"
        )

    def test_app_js_generates_no_inline_event_handlers_source_guard(self) -> None:
        js = WEB_JS.read_text(encoding="utf-8")
        offenders = re.findall(r"""on(?:click|change|submit|input)\s*=\s*["'`]""", js)
        assert not offenders, (
            f"app.js 仍在生成内联事件属性 {offenders} —— CSP 会拦死，"
            "必须改成事件委托（data-action + closest()）"
        )

    def test_app_js_still_documents_the_strict_csp_pitfall_source_guard(self) -> None:
        """修复不能把「严格 CSP 会打断内联 onclick」这个知识点删掉。"""
        js = WEB_JS.read_text(encoding="utf-8")
        assert "strict-CSP" in js or "strict CSP" in js, (
            "app.js 应保留「内联 onclick 在严格 CSP 下会失效」的注释"
        )


class TestWebApiBaseUrl:
    """API 基址必须默认同源；用户自填的地址由 CSP 的 connect-src 放行。"""

    def test_config_api_base_url_defaults_to_same_origin_source_guard(self) -> None:
        js = WEB_JS.read_text(encoding="utf-8")
        m = re.search(r"apiBaseUrl:\s*(.+)", js)
        assert m, "找不到 CONFIG.apiBaseUrl"
        value = m.group(1)
        assert "localhost" not in value and "127.0.0.1" not in value, (
            f"apiBaseUrl 默认值不得写死绝对地址（{value}）—— "
            "配合 CSP connect-src 'self' 会让整个 UI 在非 localhost:8000 来源下变死"
        )

    def test_index_html_api_base_url_not_prefilled_source_guard(self) -> None:
        html = WEB_HTML.read_text(encoding="utf-8")
        m = re.search(r'<input[^>]+id=["\']api-base-url["\'][^>]*>', html)
        assert m, "找不到 #api-base-url 输入框"
        tag = m.group(0)
        assert "localhost" not in tag and "127.0.0.1" not in tag, (
            f"#api-base-url 不得预填写死的绝对地址：{tag}"
        )


class TestWebApiKeyPlumbing:
    """配了 RLPE_API_KEY 后前端必须能把 key 送出去。"""

    def test_app_js_defines_api_access_key_source_guard(self) -> None:
        js = WEB_JS.read_text(encoding="utf-8")
        assert "X-API-Key" in js, "app.js 必须发送 X-API-Key 请求头"
        assert "apiAccessKey" in js, "app.js 必须有 apiAccessKey 配置项"

    def test_fetch_with_timeout_injects_auth_header_source_guard(self) -> None:
        """鉴权头必须在 fetchWithTimeout 内部统一注入，否则漏掉某个端点。"""
        js = WEB_JS.read_text(encoding="utf-8")
        m = re.search(r"async function fetchWithTimeout\(.*?\n\}", js, re.S)
        assert m, "找不到 fetchWithTimeout"
        assert "X-API-Key" in m.group(0) or "authHeaders" in m.group(0), (
            "fetchWithTimeout 必须统一注入鉴权头"
        )

    def test_index_html_has_api_access_key_input_source_guard(self) -> None:
        html = WEB_HTML.read_text(encoding="utf-8")
        m = re.search(r'<input[^>]+id=["\']api-access-key["\'][^>]*>', html)
        assert m, "index.html 必须提供「API 访问密钥」输入框"
        assert "password" in m.group(0), "密钥输入框必须是 password 类型"


class TestWebAuthenticatedAssets:
    """配了 RLPE_API_KEY 后，图片资源也必须能加载。

    ``<img src="...">`` **无法携带自定义请求头**，而 panel 缩略图走的是
    受保护的 ``GET /jobs/{job_id}/files/{rel}``。所以鉴权开启时，每一张
    缩略图都会 403（表格里全是裂图）。修法：用 ``fetch``（能带
    ``X-API-Key``）把图片取回来，再换成 ``blob:`` URL。
    """

    def test_thumbnails_are_not_plain_img_src_source_guard(self) -> None:
        """缩略图不能直接用 <img src="受保护地址">。"""
        js = WEB_JS.read_text(encoding="utf-8")
        m = re.search(r'<img class="thumbnail-img"[^>]*>', js)
        assert m, "找不到缩略图的 <img> 模板"
        tag = m.group(0)
        assert "data-asset-src=" in tag, (
            "缩略图必须用 data-asset-src 承载资源地址，"
            "再由 JS 带鉴权头取回后换成 blob: URL —— "
            "`<img src=...>` 送不出 X-API-Key，配了 RLPE_API_KEY 时全是裂图"
        )
        assert not re.search(r'<img[^>]*\ssrc="', tag), "缩略图模板里不得再有直接的 src 属性"

    def test_asset_loader_uses_authenticated_fetch_source_guard(self) -> None:
        """取图片必须走 fetchWithTimeout（它在内部注入 X-API-Key）。"""
        js = WEB_JS.read_text(encoding="utf-8")
        m = re.search(r"async function fetchAssetObjectUrl\(.*?\n\}", js, re.S)
        assert m, "找不到 fetchAssetObjectUrl"
        body = m.group(0)
        assert "fetchWithTimeout" in body, "取资源必须用 fetchWithTimeout —— 它会统一注入 X-API-Key"
        assert "createObjectURL" in body, "必须把响应换成 blob: URL 再交给 <img>"

    def test_asset_object_urls_are_revoked_source_guard(self) -> None:
        """表格每次筛选都会重绘，blob URL 必须回收，否则内存泄漏。"""
        js = WEB_JS.read_text(encoding="utf-8")
        assert "revokeObjectURL" in js, "blob URL 必须被 revokeObjectURL 回收"
        m = re.search(r"function releaseStaleAssetUrls\(.*?\n\}", js, re.S)
        assert m, "找不到 releaseStaleAssetUrls"
        assert "revokeObjectURL" in m.group(0), "releaseStaleAssetUrls 必须真正 revoke"

    def test_hydration_is_triggered_after_render_source_guard(self) -> None:
        """渲染完表格后必须触发水合，否则图片永远不会被取回。"""
        js = WEB_JS.read_text(encoding="utf-8")
        m = re.search(r"function renderResults\(.*?(?=\nfunction |\n    function )", js, re.S)
        assert m, "找不到 renderResults"
        assert "hydrateAssetImages(" in m.group(0), (
            "renderResults 渲染完必须调用 hydrateAssetImages() 去取回缩略图"
        )


class TestWebSvgPaths:
    """SVG path 的 d 属性必须以合法命令开头。"""

    _VALID_START = (
        "M",
        "m",
        "L",
        "l",
        "H",
        "h",
        "V",
        "v",
        "C",
        "c",
        "S",
        "s",
        "Q",
        "q",
        "T",
        "t",
        "A",
        "a",
        "Z",
        "z",
    )

    def test_all_svg_paths_start_with_valid_command_source_guard(self) -> None:
        for name, text in (("index.html", WEB_HTML.read_text(encoding="utf-8")),):
            for i, d in enumerate(re.findall(r'\sd="([^"]+)"', text)):
                head = d.strip()[:1]
                assert head in self._VALID_START, (
                    f"{name} 第 {i + 1} 个 path 的 d 以 {head!r} 开头，不是合法 SVG 命令：{d[:60]!r}"
                )

    def test_app_js_svg_paths_start_with_valid_command_source_guard(self) -> None:
        js = WEB_JS.read_text(encoding="utf-8")
        for i, d in enumerate(re.findall(r'\sd="([^"]+)"', js)):
            head = d.strip()[:1]
            assert head in self._VALID_START, (
                f"app.js 第 {i + 1} 个 path 的 d 以 {head!r} 开头：{d[:60]!r}"
            )


class TestWebPanelIdSourceMapping:
    """标签来源分类必须覆盖后端真实产出的取值。"""

    _BACKEND_SOURCES = (
        "image_ocr",
        "llm_vision",
        "llm_first",
        "caption",
        "image_panel_label",
        "multi_plate_enrich",
        "phase67_segmentation_recovery",
        "legacy",
    )

    def test_all_backend_sources_are_classified_source_guard(self) -> None:
        js = WEB_JS.read_text(encoding="utf-8")
        m = re.search(r"function getRecordStatus\(.*?\n\}", js, re.S)
        assert m, "找不到 getRecordStatus"
        body = m.group(0)
        missing = [s for s in self._BACKEND_SOURCES if s not in body]
        assert not missing, (
            f"getRecordStatus 未覆盖后端真实产出的 panel_id_source：{missing} —— "
            "未覆盖的取值会被误判成「位置回退」"
        )

    def test_unknown_source_is_not_called_positional_source_guard(self) -> None:
        js = WEB_JS.read_text(encoding="utf-8")
        m = re.search(r"function getRecordStatus\(.*?\n\}", js, re.S)
        assert m
        assert "unknown" in m.group(0).lower(), (
            "未知 panel_id_source 应收敛到独立的 unknown 档，而不是默认落到 positional"
        )


class TestWebStatsExcludeFailedRows:
    """提取失败占位行不得计入「总匹配数」。"""

    def test_app_js_knows_ingestion_warning_source_guard(self) -> None:
        js = WEB_JS.read_text(encoding="utf-8")
        assert "ingestion_warning" in js or "ingestion_error" in js, (
            "app.js 必须能识别提取失败行（metadata.ingestion_warning / ingestion_error）"
        )

    def test_update_stats_is_called_on_filter_change_source_guard(self) -> None:
        """统计卡必须跟随筛选，否则同屏出现两个互相矛盾的总数。"""
        js = WEB_JS.read_text(encoding="utf-8")
        assert js.count("updateStats(") >= 2, (
            "updateStats 只在 loadResults 后被调用一次 —— "
            "筛选后统计卡不会刷新（会与筛选行显示矛盾）"
        )


class TestWebDeleteFlow:
    """删除后前端状态必须与服务端一致。"""

    def test_file_error_and_refused_also_clear_local_record_source_guard(self) -> None:
        js = WEB_JS.read_text(encoding="utf-8")
        m = re.search(r"const actuallyRemoved = new Set\((.*?)\);", js, re.S)
        assert m, "找不到 actuallyRemoved 集合"
        body = m.group(1)
        for status in ("deleted", "file_error", "refused"):
            assert status in body, (
                f"actuallyRemoved 必须包含 {status!r} —— "
                "服务端在返回 file_error / refused 之前已把记录从 RESULT_CACHE pop 掉，"
                "前端留着卡片就成了幽灵任务"
            )

    def test_delete_refreshes_selected_button_source_guard(self) -> None:
        js = WEB_JS.read_text(encoding="utf-8")
        assert js.count("updateDeleteSelectedButton()") >= 2, (
            "updateDeleteSelectedButton 只有一个调用点 —— "
            "删除成功后「删除选中 (N)」的计数与按钮态永不刷新"
        )

    def test_load_jobs_prunes_selected_ids_source_guard(self) -> None:
        js = WEB_JS.read_text(encoding="utf-8")
        m = re.search(r"async function loadJobs\(.*?\n\}", js, re.S)
        assert m
        assert "selectedJobIds" in m.group(0), (
            "loadJobs 剔除服务端已删除的 job 时必须同步清理 selectedJobIds"
        )


class TestWebCorrectionTriState:
    """纠正表单必须支持三态（省略 image_verified）。"""

    def test_payload_can_omit_image_verified_source_guard(self) -> None:
        js = WEB_JS.read_text(encoding="utf-8")
        assert "image_verified" in js
        m = re.search(r"payload\.image_verified\s*=\s*(.+)", js)
        assert m, "找不到 payload.image_verified 赋值"
        rhs = m.group(1).strip()
        assert "!!" not in rhs, (
            f"payload.image_verified = {rhs} —— 必须读输入框的三态 value（''/true/false），"
            "永远发送 true/false 会把同 figure 下所有 panel 的核实标记清掉"
        )


class TestWebUploadLimit:
    """前端单文件上限必须与服务端一致。"""

    def test_max_file_size_matches_server_source_guard(self) -> None:
        js = WEB_JS.read_text(encoding="utf-8")
        m = re.search(r"MAX_FILE_SIZE\s*=\s*(\d+)\s*\*\s*1024\s*\*\s*1024", js)
        assert m, "找不到 MAX_FILE_SIZE 定义"
        mb = int(m.group(1))
        api_src = API_SECURITY.read_text(encoding="utf-8")
        # 服务端可能写成 `MAX_UPLOAD_SIZE_MB = 100` 或
        # `MAX_UPLOAD_SIZE_MB = _env_int("RLPE_MAX_UPLOAD_MB", 100)`，
        # 两种形式都要能取到默认值。
        m2 = re.search(r"MAX_UPLOAD_SIZE_MB\s*=\s*_env_int\(\s*[^,]+,\s*(\d+)\s*\)", api_src)
        if m2 is None:
            m2 = re.search(r"MAX_UPLOAD_SIZE_MB\s*=\s*(\d+)", api_src)
        assert m2, "找不到服务端 MAX_UPLOAD_SIZE_MB"
        server_mb = int(m2.group(1))
        assert mb == server_mb, (
            f"前端单文件上限 {mb}MB 与服务端 {server_mb}MB 不一致 —— 超限文件会白传一遍再吃 413"
        )


class TestWebAccessibilityAndTokens:
    """可达性与设计令牌的回归守卫。"""

    def test_bg_secondary_is_defined_source_guard(self) -> None:
        css = WEB_CSS.read_text(encoding="utf-8")
        root = re.search(r":root\s*\{(.*?)\}", css, re.S)
        assert root, "找不到 :root 令牌块"
        assert "--bg-secondary" in root.group(1), (
            "--bg-secondary 必须在 :root 定义 —— 否则深色模式预设卡的对比度只有 1.18:1"
        )

    def test_reduced_motion_is_handled_source_guard(self) -> None:
        css = WEB_CSS.read_text(encoding="utf-8")
        assert "prefers-reduced-motion" in css, (
            "style.css 必须处理 prefers-reduced-motion（现有 4 处无限动画）"
        )

    def test_tooltip_icons_are_focusable_source_guard(self) -> None:
        html = WEB_HTML.read_text(encoding="utf-8")
        icons = re.findall(r"<span[^>]*class=\"[^\"]*tooltip-icon[^\"]*\"[^>]*>", html)
        assert icons, "找不到 tooltip-icon 元素"
        unfocusable = [t for t in icons if "tabindex" not in t]
        assert not unfocusable, (
            f"{len(unfocusable)} 个 tooltip 不可聚焦 —— "
            "触屏设备上打不开，且 CSS 的 :focus 规则是死代码"
        )

    def test_labels_have_for_attribute_source_guard(self) -> None:
        html = WEB_HTML.read_text(encoding="utf-8")
        ids = set(re.findall(r'\bid="([^"]+)"', html))
        bad = []
        for tag in re.findall(r"<label\b[^>]*>", html):
            if "for=" not in tag:
                bad.append(tag)
                continue
            target = re.search(r'for="([^"]+)"', tag).group(1)
            if target not in ids:
                bad.append(tag)
        assert not bad, f"{len(bad)} 个 label 缺 for 或 for 指向不存在的 id：{bad[:3]}"

    def test_delete_modal_has_dialog_semantics_source_guard(self) -> None:
        html = WEB_HTML.read_text(encoding="utf-8")
        m = re.search(r'<div[^>]+id=["\']delete-modal["\'][^>]*>', html)
        assert m, "找不到 #delete-modal"
        tag = m.group(0)
        assert 'role="dialog"' in tag, '#delete-modal 必须是 role="dialog"'
        assert "aria-modal" in tag, "#delete-modal 必须带 aria-modal"

    def test_refresh_interval_max_matches_js_source_guard(self) -> None:
        html = WEB_HTML.read_text(encoding="utf-8")
        js = WEB_JS.read_text(encoding="utf-8")
        m = re.search(r'<input[^>]+id=["\']refresh-interval["\'][^>]*>', html)
        assert m, "找不到 #refresh-interval"
        tag = m.group(0)
        html_max = re.search(r'max="(\d+)"', tag)
        assert html_max, "#refresh-interval 必须声明 max"
        js_max = re.search(r"refreshSec\s*>\s*(\d+)", js) or re.search(
            r"refreshInterval\s*[<>=]+\s*(\d+)", js
        )
        if js_max:
            assert int(html_max.group(1)) >= int(js_max.group(1)), (
                f"HTML max={html_max.group(1)} 小于 JS 上限 {js_max.group(1)}"
            )


# ---------------------------------------------------------------------------
# Part 3 — PySide6 桌面端源码守卫
# ---------------------------------------------------------------------------
class TestGuiSourceGuards:
    """GUI 侧缺陷的源码守卫（只读文件，不实例化 Qt 控件）。"""

    def test_species_filter_sets_user_data_source_guard(self) -> None:
        """下拉项必须带 userData，否则 currentData() 恒为 None、筛选永不生效。"""
        src = (GUI / "results_tab.py").read_text(encoding="utf-8")
        m = re.search(r"def _refresh_filter_options\(.*?\n    def ", src, re.S)
        assert m, "找不到 _refresh_filter_options"
        body = m.group(0)
        # 注释里会提到旧的 ``addItems(species)`` 调用，只看真正的代码行。
        code = "\n".join(line for line in body.splitlines() if not line.strip().startswith("#"))
        for combo in ("_species_filter", "_family_filter"):
            seg = re.search(rf"self\.{combo}\.addItems\(", code)
            assert not seg, (
                f"{combo}.addItems(...) 不设 userData —— currentData() 恒为 None，筛选下拉完全失效"
            )
            assert re.search(rf"self\.{combo}\.addItem\([^)]*userData=", code), (
                f"{combo} 的选项必须用 addItem(label, userData=...) 添加"
            )

    def test_remove_job_removes_table_row_source_guard(self) -> None:
        """remove_job 必须同时删表格行，否则批处理后残留 2N 行幽灵。"""
        src = (GUI / "jobs_tab.py").read_text(encoding="utf-8")
        m = re.search(r"def remove_job\(.*?\n    def ", src, re.S)
        assert m, "找不到 remove_job"
        assert "removeRow" in m.group(0), (
            "remove_job 必须调用 removeRow —— 只 del self._jobs 会留下幽灵行"
        )

    def test_pipeline_worker_overrides_request_interruption_source_guard(self) -> None:
        """管线只轮询 cancel_event；requestInterruption 必须同时置该事件。"""
        src = (GUI / "pipeline_worker.py").read_text(encoding="utf-8")
        m = re.search(r"def requestInterruption\(.*?\n    def ", src, re.S)
        assert m, (
            "PipelineWorker 必须覆写 requestInterruption() —— "
            "继承的 QThread 方法只置 Qt 中断位，管线根本收不到，退出时白等 30 秒"
        )
        assert "cancel_event" in m.group(0), "requestInterruption() 必须同时设置 _cancel_event"

    def test_settings_yolo_path_validated_only_when_enabled_source_guard(self) -> None:
        """默认 yolo11x.pt 在仓库里不存在；未启用 YOLO 时不得因此拒绝保存。"""
        src = (GUI / "settings_tab.py").read_text(encoding="utf-8")
        m = re.search(r"def _save\(.*?\n    def ", src, re.S)
        assert m, "找不到 _save"
        body = m.group(0)
        yolo_idx = body.find("yolo_model_path")
        assert yolo_idx != -1, "_save 应校验 yolo_model_path"
        window = body[max(0, yolo_idx - 600) : yolo_idx + 600]
        assert re.search(r"if\s+.*(use_yolo|yolo_enabled|yolo_on)", window, re.I), (
            "YOLO 模型路径必须**仅在启用 YOLO 时**校验 —— "
            "仓库里没有 models/yolo11x.pt，无条件校验会让整页设置永远存不进去"
        )

    def test_main_window_closes_results_tab_source_guard(self) -> None:
        """closeEvent 必须调用 ResultsTab.shutdown()（Qt 不向子控件派发 closeEvent）。"""
        src = (GUI / "main_window.py").read_text(encoding="utf-8")
        m = re.search(r"def closeEvent\(.*?\n    def ", src, re.S)
        assert m, "找不到 closeEvent"
        assert "_results_tab" in m.group(0) and "shutdown" in m.group(0), (
            "closeEvent 必须调用 _results_tab.shutdown() —— "
            "否则导出/翻转线程在退出时仍在跑，进程 abort (0xC0000409)"
        )

    def test_batch_pdfs_cleared_at_batch_end_source_guard(self) -> None:
        """批处理收尾必须清空 _batch_pdfs，否则单次任务不再自动跳「结果」页。"""
        src = (GUI / "main_window.py").read_text(encoding="utf-8")
        m = re.search(r"def _start_next_batch_job\(.*?\n    def ", src, re.S)
        assert m, "找不到 _start_next_batch_job"
        body = m.group(0)
        assert re.search(r"_batch_pdfs\s*=\s*\[\]", body) or re.search(
            r"_batch_pdfs\s*=\s*list\(\)", body
        ), (
            "批处理收尾必须清空 _batch_pdfs —— "
            "否则 _on_job_finished 的「是否批处理模式」判断恒假，单次任务不跳结果页"
        )

    def test_collect_settings_includes_paleodb_endpoint_source_guard(self) -> None:
        """设置页保存的 PBDB 端点必须真的传给流水线。"""
        src = (GUI / "run_tab.py").read_text(encoding="utf-8")
        m = re.search(r"def collect_settings\(.*?\n    def ", src, re.S)
        assert m, "找不到 collect_settings"
        assert "paleodb_endpoint" in m.group(0), (
            "collect_settings 必须包含 paleodb_endpoint —— 否则设置页配的 PBDB 端点被静默忽略"
        )

    def test_ocr_lang_combo_preserves_custom_value_source_guard(self) -> None:
        """可编辑下拉的 currentData() 在 Qt6 不可靠，不能只信它。"""
        src = (GUI / "run_tab.py").read_text(encoding="utf-8")
        m = re.search(r"def collect_settings\(.*?\n    def ", src, re.S)
        assert m
        body = m.group(0)
        assert "currentText" in body, (
            "OCR 语言必须回退到 currentText() —— "
            "Qt6 的 setCurrentText 不改 currentIndex，currentData() 恒为首项，"
            "多语言值 'en,ja' 会被静默丢成 'en'"
        )


# ---------------------------------------------------------------------------
# Part 4 — 线程收尾：detach + drain（绝不 terminate）
# ---------------------------------------------------------------------------
# 事故背景（2026-10-22 defect 2）：GUI 的关闭路径上，两条互斥的规则撞在一起。
#
# * audit 2026-08-01 D20 禁止在收尾路径里杀 QThread —— 线程在 Python 帧中间
#   被砍掉，它启动的子进程（OpenDataLoader JVM、进行中的 LLM HTTP 请求）会被
#   孤儿化，临时目录也留在半截状态。
# * 但 Qt 在 **QThread 仍在运行时销毁它的 C++ 对象** 会 abort 进程
#   （``QThread: Destroyed while thread is still running`` → Windows 上
#   退出码 0xC0000409 / -1073740791）。这些 worker 都是以控件为 parent 的，
#   控件树析构就会把它们一起销毁。
#
# 本机实测（PySide6 6.11.2 / Python 3.11.16 / offscreen）：
#
# ==============================  ==========================
# 场景                              进程退出码
# ==============================  ==========================
# parented 线程，不 detach           -1073740791（abort）
# detach 了，但没有 atexit 收尾      -1073740791（abort）
# detach + atexit 收尾                   0（干净）
# ==============================  ==========================
#
# 所以正确解法是 **detach + drain**，绝不是 terminate。
class TestThreadLifecycle:
    """GUI 关闭路径的线程收尾。"""

    def test_no_terminate_anywhere_in_gui_package_source_guard(self) -> None:
        """整个 GUI 包都不得出现 .terminate()（D20）。"""
        offenders: list[str] = []
        for path in sorted(GUI.glob("*.py")):
            src = path.read_text(encoding="utf-8")
            # 去掉注释与文档字符串，只看真正的可执行代码。
            src = re.sub(r'"""[\s\S]*?"""', "", src)
            src = re.sub(r"'''[\s\S]*?'''", "", src)
            code = "\n".join(line.split("#", 1)[0] for line in src.splitlines())
            if ".terminate()" in code:
                offenders.append(path.name)
        assert not offenders, (
            f"这些文件里出现了 .terminate()：{offenders} —— "
            "D20 禁止在 GUI 收尾路径杀线程（会孤儿化 JVM / LLM 请求）"
        )

    def test_thread_lifecycle_module_provides_detach_source_guard(self) -> None:
        """必须有 detach + atexit 收尾这两件套。"""
        path = GUI / "thread_lifecycle.py"
        assert path.exists(), "缺少 rlpe/gui/thread_lifecycle.py —— 关闭路径没有安全的线程收尾手段"
        src = path.read_text(encoding="utf-8")
        assert "def detach_thread(" in src, "必须有 detach_thread()"
        assert "setParent(None)" in src, (
            "detach 必须真的把线程从控件树上摘下来 —— 否则控件树析构仍会在线程运行时销毁 QThread"
        )
        assert "atexit.register(" in src, (
            "必须有 atexit 收尾 —— 只 detach 不 drain 的话，"
            "解释器退出时照样 abort（实测退出码 -1073740791）"
        )

    def test_shutdown_paths_detach_instead_of_terminating_source_guard(self) -> None:
        """每条关闭路径在超时后都必须 detach，而不是任其被析构。"""
        targets = [
            (GUI / "run_tab.py", r"def shutdown\(.*?\n    def "),
            (GUI / "run_tab.py", r"def _on_thread_done\(.*?(?=\n    def |\Z)"),
            (GUI / "main_window.py", r"def _stop_pipeline_worker\(.*?\n    def "),
            (GUI / "main_window.py", r"def _stop_batch_export_worker\(.*?\n    def "),
            (GUI / "jobs_tab.py", r"def _shutdown_disk_scan_worker\(.*?\n    def "),
            (GUI / "jobs_tab.py", r"def _shutdown_export_worker\(.*?\n    def "),
            (GUI / "results_tab.py", r"def shutdown\(.*?\n    def "),
        ]
        for path, pattern in targets:
            src = path.read_text(encoding="utf-8")
            m = re.search(pattern, src, re.S)
            assert m, f"{path.name}: 找不到 {pattern}"
            assert "detach_thread(" in m.group(0), (
                f"{path.name}: 关闭路径在等待超时后必须 detach_thread() —— "
                "只保留引用不够（引用挂在正在被销毁的控件上），"
                "而 terminate() 被 D20 禁止"
            )

    def test_detach_and_drain_exits_cleanly(self, tmp_path) -> None:
        """行为守卫：detach + atexit 收尾 → 进程干净退出（退出码 0）。

        在子进程里跑，避免被测 Qt 生命周期问题带崩 pytest 主进程。
        """
        # NOTE: do not call pytest's importorskip helper on PySide6 here —
        # the conftest SIGSEGV guard classifies a whole test MODULE as a
        # Qt-runtime module when it sees that call (or a bare
        # ``from PySide6...`` import line), which would skip every
        # non-source-guard test in this file.
        import importlib.util
        import os
        import subprocess
        import sys

        if importlib.util.find_spec("PySide6") is None:
            pytest.skip("PySide6 未安装")

        if sys.platform == "win32":
            # Windows 上 abort 的退出码是 -1073740791（0xC0000409）。
            abort_codes = {-1073740791, 3221226505}
        else:
            abort_codes = {-6, 134}

        # 不落盘到仓库：写到 pytest 的 tmp 目录。
        script = tmp_path / "probe.py"
        script.write_text(_THREAD_LIFECYCLE_PROBE, encoding="utf-8")

        env = dict(os.environ)
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["PYTHONPATH"] = str(REPO / "src")
        env["PYTHONUTF8"] = "1"

        proc = subprocess.run(
            [sys.executable, str(script), "detach"],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
        )
        assert proc.returncode not in abort_codes, (
            "detach + atexit 收尾后进程仍然 abort（退出码 "
            f"{proc.returncode}）—— 线程收尾方案无效\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )
        assert proc.returncode == 0, (
            f"期望干净退出 0，实际 {proc.returncode}\nstderr: {proc.stderr}"
        )

    def test_stop_pipeline_worker_asks_the_worker_to_stop_first(self) -> None:
        """``_stop_pipeline_worker`` 必须先 request_cancel() 再走「已 detach」的短路。

        audit 2026-10-22（缺陷 2 的后续）：短路原本写在 ``request_cancel()``
        之前，于是 ``RunTab.shutdown()`` 已经 detach 掉的线程**再也没被要求过
        停止**——它一直跑到进程结束才被强杀。短路存在的唯一理由是「不要再等
        30 秒」，不是「不用再喊停」。
        """
        src = (GUI / "main_window.py").read_text(encoding="utf-8")
        m = re.search(r"def _stop_pipeline_worker\(.*?\n    def ", src, re.S)
        assert m, "main_window.py: 找不到 _stop_pipeline_worker"
        body = m.group(0)
        cancel_at = body.find("request_cancel()")
        detached_at = body.find("is_detached(")
        assert cancel_at != -1, "_stop_pipeline_worker 必须调用 request_cancel()"
        assert detached_at != -1, "_stop_pipeline_worker 必须有 is_detached() 短路"
        assert cancel_at < detached_at, (
            "request_cancel() 必须在 is_detached() 短路之前 —— "
            "否则被 detach 的线程永远收不到停止请求"
        )

    def test_thread_lifecycle_leaves_the_process_when_a_thread_is_stuck(self) -> None:
        """行为守卫：被 detach 的线程赖着不走时，进程不得 abort，且必须暴露失败（退出码 1）。

        事故记录（2026-10-22，offscreen 实测）：detach + atexit drain 只在
        线程于 drain 窗口内结束时才有效。线程赖着不走时，解释器收尾照样会
        销毁它的 wrapper → ``QThread: Destroyed while thread is still
        running`` → 0xC0000409 abort（退出码 -1073740791）。

        在子进程里跑，避免把 pytest 主进程带崩。
        """
        import importlib.util
        import os
        import subprocess
        import sys

        if importlib.util.find_spec("PySide6") is None:
            pytest.skip("PySide6 未安装")

        if sys.platform == "win32":
            abort_codes = {-1073740791, 3221226505}
        else:
            abort_codes = {-6, 134}

        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "stuck_probe.py"
            script.write_text(_STUCK_THREAD_PROBE, encoding="utf-8")
            env = dict(os.environ)
            env["QT_QPA_PLATFORM"] = "offscreen"
            env["PYTHONPATH"] = str(REPO / "src")
            env["PYTHONUTF8"] = "1"
            # 把 drain 窗口压到 1 s：回归测试不该为默认值烧掉 15 秒。
            env["RLPE_GUI_DRAIN_TIMEOUT_MS"] = "1000"
            proc = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True,
                text=True,
                timeout=180,
                env=env,
            )
        assert proc.returncode not in abort_codes, (
            "被 detach 的线程赖着不走时进程仍然 abort（退出码 "
            f"{proc.returncode}）—— 线程收尾方案仍有漏洞\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )
        assert proc.returncode == 1, (
            f"期望失败退出 1（不得用 0 掩盖未退出线程），实际 {proc.returncode}\n"
            f"stderr: {proc.stderr}"
        )


_STUCK_THREAD_PROBE = '''
"""Probe: a detached QThread that refuses to stop.

The thread ignores every stop request, so the drain window closes with
the thread still running. The process must then leave WITHOUT running
the interpreter's finalizers — otherwise Qt aborts it with 0xC0000409.

The Qt modules are pulled in through ``importlib`` on purpose: a literal
``from PySide6...`` import line at column 0 would make the conftest's
SIGSEGV guard classify the parent test module as a Qt-runtime module.
"""

import gc
import importlib
import sys
import time

_qtcore = importlib.import_module("PySide6.QtCore")
_qtwidgets = importlib.import_module("PySide6.QtWidgets")
QThread = _qtcore.QThread
QApplication = _qtwidgets.QApplication
QWidget = _qtwidgets.QWidget

from rlpe.gui.thread_lifecycle import detach_thread


class StuckThread(QThread):
    """Never stops, no matter what is asked of it."""

    def run(self):
        deadline = time.time() + 600
        while time.time() < deadline:
            time.sleep(0.05)


def main() -> int:
    app = QApplication(sys.argv)
    widget = QWidget()
    thread = StuckThread(parent=widget)
    thread.start()
    time.sleep(0.3)
    detach_thread(thread)
    del thread
    del widget
    gc.collect()
    app.processEvents()
    print("teardown done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


_THREAD_LIFECYCLE_PROBE = '''
"""Probe: a parented QThread that refuses to stop.

usage: probe.py detach|control

``detach``  -> uses rlpe.gui.thread_lifecycle.detach_thread() and lets the
               atexit hook drain it.  Expected process exit code: 0.
``control`` -> the historical behaviour (the widget tree owns the thread).
               Expected process exit code: the Qt abort code.

The Qt modules are pulled in through ``importlib`` on purpose: a literal
``from PySide6...`` import line at column 0 would make the conftest's
SIGSEGV guard classify THIS test module as a Qt-runtime module and skip
every non-source-guard test in it.
"""

import gc
import importlib
import sys
import time

_qtcore = importlib.import_module("PySide6.QtCore")
_qtwidgets = importlib.import_module("PySide6.QtWidgets")
QThread = _qtcore.QThread
QApplication = _qtwidgets.QApplication
QWidget = _qtwidgets.QWidget

from rlpe.gui.thread_lifecycle import detach_thread


class SlowThread(QThread):
    def run(self):
        deadline = time.time() + 1.5
        while time.time() < deadline:
            time.sleep(0.05)


def main() -> int:
    mode = sys.argv[1]
    app = QApplication(sys.argv)
    widget = QWidget()
    thread = SlowThread(parent=widget)
    thread.start()
    time.sleep(0.3)
    if mode == "detach":
        detach_thread(thread)
    del thread
    del widget
    gc.collect()
    app.processEvents()
    print("teardown done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''
