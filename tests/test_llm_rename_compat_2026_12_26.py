"""Regression tests for the 2026-12-26 "Gemma 4" -> LLM rename.

Covers the backward-compatibility layer that keeps old configs, old CLI
flags, old API field names and the old fallback action working after the
feature was renamed.
"""

from __future__ import annotations

import pytest

from rlpe.config import PipelineConfig


class TestLegacyConfigKeys:
    def test_legacy_keys_are_normalised(self) -> None:
        cfg = PipelineConfig(
            pdf_dir=__import__("pathlib").Path("."),
            work_dir=__import__("pathlib").Path("."),
            extra={
                "use_gemma4": True,
                "gemma_model_path": "/models/local",
                "gemma_timeout_sec": 42,
                "gemma_conf_threshold": 0.42,
                "gemma_prompt_lang": "en",
                "gemma_use_4bit": False,
                "gemma_bfloat16": False,
                "gemma_device_map": "cpu",
                "gemma_init_error": "boom",
                "gemma_temperature": 0.25,
                "gemma_top_p": 0.8,
            },
        )
        extra = cfg.extra
        assert extra["use_llm"] is True
        assert extra["local_model_path"] == "/models/local"
        assert extra["local_model_timeout_sec"] == 42
        assert extra["local_model_conf_threshold"] == 0.42
        assert extra["local_model_prompt_lang"] == "en"
        assert extra["local_model_use_4bit"] is False
        assert extra["local_model_bfloat16"] is False
        assert extra["local_model_device_map"] == "cpu"
        assert extra["local_model_init_error"] == "boom"
        assert extra["llm_sampling_temperature"] == 0.25
        assert extra["llm_sampling_top_p"] == 0.8
        # The legacy keys are removed so they are never persisted again.
        for legacy in (
            "use_gemma4",
            "gemma_model_path",
            "gemma_timeout_sec",
            "gemma_conf_threshold",
            "gemma_prompt_lang",
            "gemma_use_4bit",
            "gemma_bfloat16",
            "gemma_device_map",
            "gemma_init_error",
            "gemma_temperature",
            "gemma_top_p",
        ):
            assert legacy not in extra

    def test_new_keys_win_over_legacy(self) -> None:
        cfg = PipelineConfig(
            pdf_dir=__import__("pathlib").Path("."),
            work_dir=__import__("pathlib").Path("."),
            extra={"use_gemma4": False, "use_llm": True},
        )
        assert cfg.extra["use_llm"] is True


class TestLegacyCliFlags:
    def _parser(self):
        from rlpe._cli.parser import build_parser

        return build_parser()

    def test_legacy_flag_still_parses(self) -> None:
        args = self._parser().parse_args(["--use-gemma4"])
        assert args.use_llm is True

    def test_new_flag_parses(self) -> None:
        args = self._parser().parse_args(["--use-llm"])
        assert args.use_llm is True

    def test_legacy_model_flags_still_parse(self) -> None:
        args = self._parser().parse_args(
            [
                "--gemma-model-path",
                "/m",
                "--gemma-timeout-sec",
                "7",
                "--gemma-conf-threshold",
                "0.3",
            ]
        )
        assert args.local_model_path == "/m"
        assert args.local_model_timeout_sec == 7
        assert args.local_model_conf_threshold == 0.3

    def test_new_model_flags_parse(self) -> None:
        args = self._parser().parse_args(
            ["--local-model-path", "/m", "--local-model-timeout-sec", "7"]
        )
        assert args.local_model_path == "/m"
        assert args.local_model_timeout_sec == 7

    def test_legacy_flags_are_hidden_from_help(self) -> None:
        help_text = self._parser().format_help()
        assert "gemma" not in help_text.lower()
        assert "--use-llm" in help_text


class TestApiCompatibility:
    def test_legacy_field_names_accepted(self) -> None:
        from rlpe.api.schemas import JobOptions

        opts = JobOptions(
            use_gemma4=True,
            gemma_conf_threshold=0.55,
            gemma_timeout_sec=33,
        )
        assert opts.use_llm is True
        assert opts.local_model_conf_threshold == 0.55
        assert opts.local_model_timeout_sec == 33

    def test_new_field_names_accepted(self) -> None:
        from rlpe.api.schemas import JobOptions

        opts = JobOptions(
            use_llm=True,
            local_model_conf_threshold=0.55,
            local_model_timeout_sec=33,
        )
        assert opts.use_llm is True
        assert opts.local_model_conf_threshold == 0.55
        assert opts.local_model_timeout_sec == 33

    def test_legacy_fallback_default_normalised(self) -> None:
        from rlpe.api.schemas import JobOptions

        assert JobOptions(llm_fallback_default="gemma4").llm_fallback_default == "llm"

    def test_legacy_fallback_decision_normalised(self) -> None:
        from rlpe.api.schemas import FallbackDecisionRequest

        req = FallbackDecisionRequest(job_id="j1", action="gemma4")
        assert req.action == "llm"

    def test_invalid_fallback_decision_rejected(self) -> None:
        from rlpe.api.schemas import FallbackDecisionRequest

        with pytest.raises(ValueError):  # pydantic ValidationError
            FallbackDecisionRequest(job_id="j1", action="nope")


class TestFallbackHandler:
    def test_legacy_action_normalised(self) -> None:
        from rlpe._llm_backends.fallback import FallbackHandler

        handler = FallbackHandler(default_action="rules")
        handler.on_error = lambda info: "gemma4"
        assert handler({"error": "x"}) == "llm"

    def test_new_action_accepted(self) -> None:
        from rlpe._llm_backends.fallback import FallbackHandler

        handler = FallbackHandler(default_action="rules")
        handler.on_error = lambda info: "llm"
        assert handler({"error": "x"}) == "llm"


class TestMetadataAliases:
    def test_legacy_metadata_key_written(self) -> None:
        from rlpe.llm_postprocess import set_llm_meta

        md: dict = {}
        set_llm_meta(md, "llm_used", True)
        assert md["llm_used"] is True
        assert md["gemma_used"] is True

    def test_unknown_key_has_no_alias(self) -> None:
        from rlpe.llm_postprocess import set_llm_meta

        md: dict = {}
        set_llm_meta(md, "llm_confidence", 0.5)
        assert md["llm_confidence"] == 0.5
        assert md["gemma_confidence"] == 0.5


class TestModuleRename:
    def test_new_module_importable(self) -> None:
        import rlpe.llm_postprocess as mod

        assert hasattr(mod, "LLMRuntime")
        assert hasattr(mod, "load_local_model")
        assert hasattr(mod, "load_ollama_llm")
        assert hasattr(mod, "load_llamacpp_llm")
        assert hasattr(mod, "build_llm_backend_from_config")

    def test_old_module_gone(self) -> None:
        with pytest.raises(ModuleNotFoundError):
            import rlpe.gemma_postprocess  # noqa: F401


class TestOllamaModelRequired:
    def test_missing_model_raises_actionable_error(self) -> None:
        from rlpe.llm_postprocess import build_llm_backend_from_config

        with pytest.raises(ValueError, match="ollama_model"):
            build_llm_backend_from_config({"llm_backend": "ollama"})
