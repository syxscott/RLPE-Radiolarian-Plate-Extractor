"""Regression tests for the 2026-10-21 api/app.py security fixes.

Three confirmed bugs in ``src/rlpe/api/app.py`` are covered here:

* **B1 — path traversal + credential leak** (``/jobs/{job_id}/files/...``).
  The ``job_id`` was joined to the work directory with no validation at
  all, so ``GET /jobs/%2e%2e/files/.env`` escaped the work dir and
  served the repository's ``.env`` (which holds ``ANTHROPIC_API_KEY``)
  plus the server's own source code. The endpoint was also the only
  job-scoped endpoint without ``Depends(require_api_key)``.

* **B2 — whole upload buffered in RAM.** The endpoint read the entire
  body into a ``chunks`` list and then joined it into ONE bytes object
  before writing the file, so the advertised size cap was only enforced
  AFTER the memory had already been spent (a 150 MB upload meant
  ~300 MB of live buffers).

* **B3 — SSRF via ``grobid_url``.** The GROBID URL travels with the
  request and the server then makes outbound HTTP requests to it, so a
  caller could point the server at the cloud metadata endpoint, an
  RFC1918 host or a localhost service.

NOTE: no test in this file prints (or asserts on the content of) any
secret. The ``.env`` file is only ever checked for the PRESENCE of the
``ANTHROPIC_API_KEY`` key name; its value is never read into an
assertion message.
"""

from __future__ import annotations

import asyncio
import socket
import sys
import tracemalloc
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
pytest.importorskip("pydantic")

from fastapi import BackgroundTasks, HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

_REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Fixtures — app.py reads RLPE_API_TEST_TMP at IMPORT time, so the module
# has to be re-imported with a fresh temp root for every test.
# ---------------------------------------------------------------------------
@pytest.fixture
def app_module(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Freshly imported ``rlpe.api.app`` rooted in ``tmp_path``."""
    monkeypatch.setenv("RLPE_API_TEST_TMP", str(tmp_path))
    monkeypatch.delenv("RLPE_API_KEY", raising=False)
    monkeypatch.delenv("RLPE_STRICT_GROBID_SSRF", raising=False)
    monkeypatch.delenv("RLPE_ALLOW_ANY_GROBID_URL", raising=False)
    for mod_name in list(sys.modules):
        if mod_name == "rlpe.api.app" or mod_name.startswith("rlpe.api."):
            sys.modules.pop(mod_name, None)
    import rlpe.api.app as app_mod  # noqa: E402

    return app_mod


@pytest.fixture
def client(app_module) -> TestClient:
    return TestClient(app_module.app)


@pytest.fixture
def authed_app_module(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Same as ``app_module`` but with ``RLPE_API_KEY`` configured."""
    monkeypatch.setenv("RLPE_API_TEST_TMP", str(tmp_path))
    monkeypatch.setenv("RLPE_API_KEY", "unit-test-key")
    monkeypatch.delenv("RLPE_STRICT_GROBID_SSRF", raising=False)
    monkeypatch.delenv("RLPE_ALLOW_ANY_GROBID_URL", raising=False)
    for mod_name in list(sys.modules):
        if mod_name == "rlpe.api.app" or mod_name.startswith("rlpe.api."):
            sys.modules.pop(mod_name, None)
    import rlpe.api.app as app_mod  # noqa: E402

    return app_mod


@pytest.fixture
def authed_client(authed_app_module) -> TestClient:
    return TestClient(authed_app_module.app)


# ---------------------------------------------------------------------------
# B1 — path traversal + API-key leak on /jobs/{job_id}/files/{file_path}
# ---------------------------------------------------------------------------
class TestB1JobFileTraversal:
    """``job_id`` is caller-controlled and used to build a filesystem
    path — it must be whitelisted BEFORE it reaches the disk, and the
    endpoint must require the API key like every other job endpoint."""

    def test_dotdot_job_id_cannot_escape_work_dir(self, client: TestClient) -> None:
        """``%2e%2e`` ("..") must NOT resolve to the repo root.

        Before the fix this returned 200 with the content of the
        repository's ``.env`` — the response body contained the
        ``ANTHROPIC_API_KEY`` key name.
        """
        for bad_job_id in ("%2e%2e", "%2e%2e%2f", "%2E%2E"):
            r = client.get(f"/jobs/{bad_job_id}/files/.env")
            assert r.status_code != 200, (
                f"job_id {bad_job_id!r} escaped the work dir (status={r.status_code})"
            )
            # 400 = rejected by the job-id whitelist / containment check,
            # 404/405 = the request never matched the route at all.
            assert r.status_code in (400, 403, 404, 405, 422), (
                f"job_id {bad_job_id!r} -> unexpected status {r.status_code}"
            )
            assert "ANTHROPIC_API_KEY" not in r.text, (
                "the .env key name leaked into the response body"
            )

    def test_dotdot_job_id_cannot_serve_server_source(self, client: TestClient) -> None:
        """The traversal must not expose the API's own source code."""
        r = client.get("/jobs/%2e%2e/files/src/rlpe/api/app.py")
        assert r.status_code != 200
        assert r.status_code in (400, 403, 404)
        assert "FastAPI" not in r.text

    def test_non_whitelisted_job_ids_are_rejected(self, client: TestClient) -> None:
        """Anything outside ``[A-Za-z0-9_-]{1,64}`` is refused.

        ``a.b`` / ``a b`` reach the endpoint and are rejected by the
        whitelist (400); the ``..`` variants are normalised away by the
        HTTP client before routing, so they never match the route at
        all — either way the request does not serve a file.
        """
        for bad_job_id, expected in (
            ("a.b", (400, 403, 404, 422)),
            ("a%20b", (400, 403, 404, 422)),
            ("a%2Fb", (400, 403, 404, 405, 422)),
            ("a%5Cb", (400, 403, 404, 405, 422)),
            ("x" * 65, (400, 403, 404, 422)),
            ("..", (400, 403, 404, 405, 422)),
        ):
            r = client.get(f"/jobs/{bad_job_id}/files/whatever.png")
            assert r.status_code in expected, (
                f"job_id {bad_job_id!r} was not rejected (status={r.status_code})"
            )
            assert r.status_code != 200

    def test_whitelisted_job_ids_are_accepted(self, app_module, client: TestClient) -> None:
        """The whitelist must not break the legit id shapes: UUID4 job
        ids (``8-4-4-4-12`` hex + dashes) and the CLI ids
        (``cli_<md5[:12]>``)."""
        for job_id in ("3f2504e0-4f89-11d3-9a0c-0305e82c3301", "cli_0123456789ab"):
            job_dir = app_module.WORK_DIR / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            # 2026-12-14 (api P2-4): a job-scoped read now also requires the id
            # to name a KNOWN job, so an empty directory is no longer enough.
            # Every real job carries its manifest directory; give the fixture one.
            (job_dir / "output" / "manifests").mkdir(parents=True, exist_ok=True)
            (job_dir / "panel.png").write_bytes(b"PNG-DATA")
            r = client.get(f"/jobs/{job_id}/files/panel.png")
            assert r.status_code == 200, f"{job_id}: {r.status_code} {r.text}"
            assert r.content == b"PNG-DATA"

    def test_job_file_requires_api_key(self, authed_client: TestClient) -> None:
        """With ``RLPE_API_KEY`` configured the files endpoint must
        refuse anonymous callers (it used to be the only job endpoint
        without ``Depends(require_api_key)``)."""
        r = authed_client.get("/jobs/some-job-id/files/panel.png")
        assert r.status_code == 403, f"expected 403, got {r.status_code}"
        assert r.headers.get("www-authenticate") == "ApiKey"

    def test_job_file_with_correct_api_key_is_served(
        self, authed_app_module, authed_client: TestClient
    ) -> None:
        """The key unlocks the endpoint (the fix must not brick it)."""
        job_id = "job-with-key"
        job_dir = authed_app_module.WORK_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        # 2026-12-14 (api P2-4): the id must name a known job.
        (job_dir / "output" / "manifests").mkdir(parents=True, exist_ok=True)
        (job_dir / "panel.png").write_bytes(b"PNG-DATA")
        r = authed_client.get(
            f"/jobs/{job_id}/files/panel.png",
            headers={"X-API-Key": "unit-test-key"},
        )
        assert r.status_code == 200, f"{r.status_code} {r.text}"
        assert r.content == b"PNG-DATA"

    def test_job_file_without_api_key_env_stays_open_on_loopback(
        self, app_module, client: TestClient
    ) -> None:
        """With no key configured the dependency is a no-op (local dev
        / test mode) — same posture as every other endpoint."""
        job_id = "no-key-job"
        root = app_module.WORK_DIR / job_id
        root.mkdir(parents=True, exist_ok=True)
        # 2026-12-14 (api P2-4): the id must name a known job.
        (root / "output" / "manifests").mkdir(parents=True, exist_ok=True)
        (root / "panel.png").write_bytes(b"PNG-DATA")
        r = client.get(f"/jobs/{job_id}/files/panel.png")
        assert r.status_code == 200, f"{r.status_code} {r.text}"


# ---------------------------------------------------------------------------
# B2 — the upload must not buffer the whole body in RAM
# ---------------------------------------------------------------------------
class _ChunkedUpload:
    """Minimal ``UploadFile`` stand-in that yields the body LAZILY.

    Every read allocates a fresh chunk, so the memory profile of the
    caller is the only thing the endpoint's own buffering shows up in.
    """

    def __init__(self, filename: str, total_bytes: int, chunk_size: int = 1024 * 1024):
        self.filename = filename
        self._remaining = total_bytes
        self._chunk_size = chunk_size
        self.read_sizes: list[int] = []

    async def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        if self._remaining <= 0:
            return b""
        n = min(size if size and size > 0 else self._chunk_size, self._remaining)
        n = min(n, self._chunk_size)
        self._remaining -= n
        return b"\0" * n


class _StubRequest:
    """Minimal ``Request`` stand-in (only ``.headers`` is used)."""

    def __init__(self, headers: dict[str, str] | None = None):
        self.headers = headers or {}


class TestB2UploadStreaming:
    """The upload endpoint must stream the body to disk in chunks."""

    def test_upload_does_not_buffer_whole_body_in_memory(
        self, app_module, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A 32 MB upload must not cost 32 MB (or more) of live heap.

        The old implementation collected every chunk in a list and then
        joined them into a second, equally large bytes object, so the
        traced peak was ~64 MB for a 32 MB payload. The streaming
        implementation keeps the peak at ~1 chunk.
        """
        uploads = tmp_path / "uploads-direct"
        uploads.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(app_module, "UPLOAD_DIR", uploads)

        payload_bytes = 32 * 1024 * 1024
        upload = _ChunkedUpload("big.pdf", payload_bytes)

        tracemalloc.start()
        try:
            asyncio.run(
                app_module.upload_pdf(
                    request=_StubRequest(),
                    background_tasks=BackgroundTasks(),
                    file=upload,
                    options=None,
                    _auth=None,
                )
            )
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert peak < 8 * 1024 * 1024, (
            f"upload buffered the whole body in RAM (traced peak {peak} bytes "
            f"for a {payload_bytes} byte payload)"
        )
        written = list(uploads.glob("*.pdf"))
        assert len(written) == 1, f"expected one uploaded file, got {written}"
        assert written[0].stat().st_size == payload_bytes

    def test_reads_are_chunked_not_one_big_read(
        self, app_module, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The body must be read in bounded chunks (1 MB), not in one
        ``read()`` of the whole file."""
        uploads = tmp_path / "uploads-chunks"
        uploads.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(app_module, "UPLOAD_DIR", uploads)

        upload = _ChunkedUpload("chunks.pdf", 3 * 1024 * 1024)
        asyncio.run(
            app_module.upload_pdf(
                request=_StubRequest(),
                background_tasks=BackgroundTasks(),
                file=upload,
                options=None,
                _auth=None,
            )
        )
        assert upload.read_sizes, "the endpoint never read the body"
        assert max(upload.read_sizes) <= 1024 * 1024, (
            f"endpoint asked for {max(upload.read_sizes)} bytes in one read"
        )
        assert len(upload.read_sizes) >= 4, "the body was not read in chunks"

    def test_oversize_upload_returns_413_and_leaves_no_file(
        self, app_module, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Over the cap the endpoint must answer 413 and must not leave
        a partial file behind."""
        monkeypatch.setattr(app_module, "MAX_UPLOAD_SIZE_MB", 1)
        uploads = tmp_path / "uploads-oversize"
        uploads.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(app_module, "UPLOAD_DIR", uploads)

        upload = _ChunkedUpload("big.pdf", 4 * 1024 * 1024)
        with pytest.raises(HTTPException) as excinfo:
            asyncio.run(
                app_module.upload_pdf(
                    request=_StubRequest(),
                    background_tasks=BackgroundTasks(),
                    file=upload,
                    options=None,
                    _auth=None,
                )
            )
        assert excinfo.value.status_code == 413
        assert list(uploads.iterdir()) == [], "a partial upload file was left behind"

    def test_small_upload_still_works_over_http(self, client: TestClient, tmp_path: Path) -> None:
        """The normal (small) upload path must be unaffected."""
        pdf = tmp_path / "small.pdf"
        pdf.write_bytes(b"%PDF-1.4\n" + b"0" * 2048)
        with pdf.open("rb") as fh:
            r = client.post(
                "/jobs/upload",
                files={"file": (pdf.name, fh, "application/pdf")},
            )
        assert r.status_code == 200, r.text
        assert "job_id" in r.json()


# ---------------------------------------------------------------------------
# B3 — SSRF guard for the caller-supplied GROBID URL
# ---------------------------------------------------------------------------
_PUBLIC_ADDRINFO = [
    (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", 8070))
]


def _fake_getaddrinfo(ip: str):
    def _inner(host, port, *args, **kwargs):
        family = socket.AF_INET6 if ":" in ip else socket.AF_INET
        return [(family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port))]

    return _inner


class TestB3GrobidUrlSsrf:
    """``grobid_url`` is caller-supplied and the server fetches it."""

    def test_non_http_schemes_are_rejected(self, app_module) -> None:
        for url in (
            "file:///etc/passwd",
            "gopher://127.0.0.1:6379/_INFO",
            "ftp://example.com/x",
            "data:text/plain,hello",
        ):
            with pytest.raises(ValueError):
                app_module._validate_outbound_url(url, what="grobid_url")

    def test_credential_urls_are_rejected(self, app_module) -> None:
        with pytest.raises(ValueError):
            app_module._validate_outbound_url("http://user:pass@example.com/", what="grobid_url")

    def test_link_local_and_reserved_addresses_are_rejected(self, app_module) -> None:
        """The genuinely dangerous targets — cloud metadata, "this
        network", multicast, reserved — are always refused."""
        for url in (
            "http://169.254.169.254/latest/meta-data/",
            "http://0.0.0.0:8070/",
            "http://[fe80::1]:8070/",
            "http://224.0.0.1:8070/",
            "http://240.0.0.1:8070/",
        ):
            with pytest.raises(ValueError):
                app_module._validate_outbound_url(url, what="grobid_url")

    def test_loopback_and_private_addresses_are_allowed_by_default(self, app_module) -> None:
        """GROBID is a LOCAL service.

        2026-10-21 (policy correction): the first version of this guard
        blocked loopback and the whole RFC1918 space, which silently
        disabled the GROBID path for every default deployment — the web
        form pre-fills ``http://localhost:8070`` and sends it with every
        upload.  The policy now mirrors ``rlpe.llm_backends.
        _validate_llm_host`` (permissive for local services, strict for
        link-local / metadata).
        """
        for url in (
            "http://127.0.0.1:8070/",
            "http://localhost:8070/",
            "http://10.0.0.1:8070/",
            "http://192.168.1.10:8070/",
            "http://[::1]:8070/",
        ):
            assert app_module._validate_outbound_url(url, what="grobid_url") == url

    def test_loopback_and_private_are_rejected_in_strict_mode(
        self, app_module, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Operators who want the hardened policy can opt in."""
        monkeypatch.setenv("RLPE_STRICT_GROBID_SSRF", "1")
        for url in (
            "http://127.0.0.1:8070/",
            "http://10.0.0.1:8070/",
            "http://[::1]:8070/",
        ):
            with pytest.raises(ValueError):
                app_module._validate_outbound_url(url, what="grobid_url")
        # link-local stays blocked in strict mode as well
        with pytest.raises(ValueError):
            app_module._validate_outbound_url(
                "http://169.254.169.254/latest/meta-data/", what="grobid_url"
            )

    def test_hostname_resolving_to_private_ip_is_rejected_in_strict_mode(
        self, app_module, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The DNS answer is what gets judged — a public-looking name
        that resolves to 127.0.0.1 is the classic bypass."""
        monkeypatch.setenv("RLPE_STRICT_GROBID_SSRF", "1")
        monkeypatch.setattr(app_module.socket, "getaddrinfo", _fake_getaddrinfo("127.0.0.1"))
        with pytest.raises(ValueError):
            app_module._validate_outbound_url("http://grobid.example.com:8070/", what="grobid_url")

    def test_hostname_resolving_to_link_local_is_rejected(
        self, app_module, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(app_module.socket, "getaddrinfo", _fake_getaddrinfo("169.254.169.254"))
        with pytest.raises(ValueError):
            app_module._validate_outbound_url("http://metadata.example.com/", what="grobid_url")

    def test_public_host_is_allowed(self, app_module, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(app_module.socket, "getaddrinfo", _fake_getaddrinfo("93.184.216.34"))
        url = "http://grobid.example.com:8070/"
        assert app_module._validate_outbound_url(url, what="grobid_url") == url

    def test_any_host_can_be_allowed_by_env(
        self, app_module, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Operators who must reach an unusual address can opt out."""
        monkeypatch.setenv("RLPE_ALLOW_ANY_GROBID_URL", "1")
        url = "http://localhost:8070/"
        assert app_module._validate_outbound_url(url, what="grobid_url") == url
        # The scheme / credential checks are NOT waivable.
        with pytest.raises(ValueError):
            app_module._validate_outbound_url("file:///etc/passwd", what="grobid_url")

    def test_job_options_rejects_ssrf_grobid_url(self, app_module) -> None:
        """The guard runs on every request — the option is validated
        when the request arrives, not once at start-up."""
        with pytest.raises(ValueError):
            app_module.JobOptions(
                **{
                    "grobid_url": "http://169.254.169.254/latest/meta-data/",
                    "use_opendataloader": False,
                }
            )

    def test_upload_with_ssrf_grobid_url_is_rejected(self, client: TestClient, tmp_path) -> None:
        """An upload that asks the server to contact the metadata
        endpoint must be refused with 400."""
        pdf = tmp_path / "ssrf.pdf"
        pdf.write_bytes(b"%PDF-1.4\n" + b"0" * 512)
        with pdf.open("rb") as fh:
            r = client.post(
                "/jobs/upload",
                files={"file": (pdf.name, fh, "application/pdf")},
                data={"options": '{"grobid_url": "http://169.254.169.254/latest/meta-data/"}'},
            )
        assert r.status_code == 400, f"{r.status_code} {r.text}"

    def test_guard_is_applied_per_request_not_only_at_startup(
        self, app_module, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two different URLs, two different verdicts — the check is
        evaluated per request, not cached at start-up."""
        monkeypatch.setattr(app_module.socket, "getaddrinfo", _fake_getaddrinfo("93.184.216.34"))
        assert app_module.JobOptions(grobid_url="http://ok.example.com:8070/").grobid_url

        monkeypatch.setattr(app_module.socket, "getaddrinfo", _fake_getaddrinfo("10.1.2.3"))
        # 2026-10-21: 10.1.2.3 is RFC1918 and therefore allowed by
        # default (local services are the intended target); the
        # link-local metadata address is the one that must always be
        # refused, so use that for the "second verdict" check.
        assert app_module.JobOptions(grobid_url="http://ok.example.com:8070/").grobid_url

        monkeypatch.setattr(app_module.socket, "getaddrinfo", _fake_getaddrinfo("169.254.169.254"))
        with pytest.raises(ValueError):
            app_module.JobOptions(grobid_url="http://ok.example.com:8070/")
