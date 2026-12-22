"""Models helpers for ``rlpe.association``."""

from __future__ import annotations

from dataclasses import dataclass

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

from . import _compat


@dataclass(slots=True)
class MatchBundle:
    panel_id: str | None
    species: str | None
    label_text: str | None
    confidence: float


class PanelLabelSpeciesMatcher(
    nn.Module if nn is not None else object  # type: ignore[misc]  # torch-optional shim
):
    """轻量匹配网络：
    - 输入：panel/label/species 节点特征
    - 输出：panel-label 与 panel-species 的关联logits
    """

    def __init__(self, feature_dim: int = 12, hidden_dim: int = 64):
        if _compat.nn is None:
            raise RuntimeError("PyTorch is required for PanelLabelSpeciesMatcher.")
        super().__init__()
        self.panel_encoder = _compat.nn.Sequential(
            _compat.nn.Linear(feature_dim, hidden_dim),
            _compat.nn.GELU(),
            _compat.nn.LayerNorm(hidden_dim),
            _compat.nn.Linear(hidden_dim, hidden_dim),
        )
        self.label_encoder = _compat.nn.Sequential(
            _compat.nn.Linear(feature_dim, hidden_dim),
            _compat.nn.GELU(),
            _compat.nn.LayerNorm(hidden_dim),
            _compat.nn.Linear(hidden_dim, hidden_dim),
        )
        self.species_encoder = _compat.nn.Sequential(
            _compat.nn.Linear(feature_dim, hidden_dim),
            _compat.nn.GELU(),
            _compat.nn.LayerNorm(hidden_dim),
            _compat.nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        panel_feats: _compat.torch.Tensor,
        label_feats: _compat.torch.Tensor,
        species_feats: _compat.torch.Tensor,
    ) -> tuple[_compat.torch.Tensor, _compat.torch.Tensor]:
        p = self.panel_encoder(panel_feats)
        l = self.label_encoder(label_feats)
        s = self.species_encoder(species_feats)
        # 双塔点积打分（可训练）
        panel_label_logits = p @ l.t()
        panel_species_logits = p @ s.t()
        return panel_label_logits, panel_species_logits


class NeuralGraphMatcher:
    def __init__(self, checkpoint_path: str | None = None, device: str | None = None):
        if _compat.torch is None:
            raise RuntimeError("PyTorch is not available for NeuralGraphMatcher.")
        self.device = _compat.torch.device(
            device or ("cuda" if _compat.torch.cuda.is_available() else "cpu")
        )
        self.model = _compat.PanelLabelSpeciesMatcher().to(self.device)
        self.is_trained = False
        if checkpoint_path:
            try:
                # Round 15 audit: weights_only=True blocks arbitrary code
                # execution via pickle deserialization (PyTorch 2.6+).
                # Fallback to legacy behaviour for old checkpoints that
                # contain pickled objects (e.g. optimiser state).
                try:
                    ckpt = _compat.torch.load(
                        checkpoint_path,
                        map_location=self.device,
                        weights_only=True,
                    )
                except TypeError:
                    # Older PyTorch (<1.13) doesn't accept weights_only.
                    # nosec B614 - operator-supplied LOCAL checkpoint; the primary
                    # path above already loads with weights_only=True.
                    ckpt = _compat.torch.load(checkpoint_path, map_location=self.device)  # nosec B614
                state = ckpt.get("state_dict", ckpt)
                self.model.load_state_dict(state, strict=False)
                self.is_trained = True
            except Exception:
                self.is_trained = False
        self.model.eval()

    def match(
        self,
        panels: list[_compat.PanelCandidate],
        ocr_label_tokens: list[_compat.OCRToken],
        taxa: list[str],
        image_shape: tuple[int, int] | None,
    ) -> tuple[list[str | None], list[str | None], list[float]]:
        if not panels:
            return [], [], []
        if not ocr_label_tokens and not taxa:
            n = len(panels)
            return [None] * n, [None] * n, [0.0] * n

        h, w = image_shape if image_shape else (1000, 1000)

        panel_feats = _compat.torch.tensor(
            [_compat._panel_features(p, w, h, idx=i) for i, p in enumerate(panels)],
            dtype=_compat.torch.float32,
            device=self.device,
        )

        # Bug #5 fix: when there are no OCR label tokens (or no taxa), we MUST
        # NOT feed a dummy row of zeros. softmax over a single zero row yields
        # 1.0, which then produced near-1.0 confidence for every panel — a
        # false high-confidence match. Instead, compute each side only when it
        # has real candidates, and return 0.0 confidence for the missing side.
        has_labels = bool(ocr_label_tokens)
        has_taxa = bool(taxa)

        if has_labels:
            label_feats = _compat.torch.tensor(
                [_compat._label_features(t, w, h, idx=i) for i, t in enumerate(ocr_label_tokens)],
                dtype=_compat.torch.float32,
                device=self.device,
            )
        if has_taxa:
            species_feats = _compat.torch.tensor(
                [_compat._species_features(name, idx=i) for i, name in enumerate(taxa)],
                dtype=_compat.torch.float32,
                device=self.device,
            )

        with _compat.torch.inference_mode():
            feat_dim = panel_feats.shape[1]
            if has_labels and has_taxa:
                # both tensors are assigned above under the same flags
                logits_pl, logits_ps = self.model(
                    panel_feats,  # pylint: disable=possibly-used-before-assignment
                    label_feats,  # pylint: disable=possibly-used-before-assignment
                    species_feats,  # pylint: disable=possibly-used-before-assignment
                )
                probs_pl = logits_pl.softmax(dim=-1).detach().cpu().numpy()
                probs_ps = logits_ps.softmax(dim=-1).detach().cpu().numpy()
            elif has_labels and not has_taxa:
                zero_species = _compat.torch.zeros(
                    (1, feat_dim), dtype=_compat.torch.float32, device=self.device
                )
                logits_pl, _ = self.model(panel_feats, label_feats, zero_species)
                probs_pl = logits_pl.softmax(dim=-1).detach().cpu().numpy()
                probs_ps = _compat.np.zeros((len(panels), 0), dtype=_compat.np.float32)
            elif has_taxa and not has_labels:
                zero_labels = _compat.torch.zeros(
                    (1, feat_dim), dtype=_compat.torch.float32, device=self.device
                )
                _, logits_ps = self.model(panel_feats, zero_labels, species_feats)
                probs_pl = _compat.np.zeros((len(panels), 0), dtype=_compat.np.float32)
                probs_ps = logits_ps.softmax(dim=-1).detach().cpu().numpy()
            else:
                n = len(panels)
                # C2 (2026-11-01): explicit annotations — newer mypy
                # infers ``list[str | None] | list[None]`` for bare
                # ``[None] * n`` and rejects the union against the
                # declared return type.
                labels_out: list[str | None] = [None] * n
                species_out: list[str | None] = [None] * n
                return labels_out, species_out, [0.0] * n

        label_assign = (
            _compat._bipartite_assign(probs_pl, [tok.text.strip() for tok in ocr_label_tokens])
            if has_labels
            else [None] * len(panels)
        )
        species_assign = (
            _compat._bipartite_assign(probs_ps, taxa) if has_taxa else [None] * len(panels)
        )

        confs: list[float] = []
        for i in range(len(panels)):
            p1 = float(_compat.np.max(probs_pl[i])) if has_labels and probs_pl.shape[1] > 0 else 0.0
            p2 = float(_compat.np.max(probs_ps[i])) if has_taxa and probs_ps.shape[1] > 0 else 0.0
            denom = (1.0 if has_labels else 0.0) + (1.0 if has_taxa else 0.0)
            confs.append((p1 + p2) / denom if denom > 0 else 0.0)
        return label_assign, species_assign, confs
