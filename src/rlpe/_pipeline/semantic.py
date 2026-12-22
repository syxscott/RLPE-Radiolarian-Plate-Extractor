"""Compatibility facade for pipeline semantic orchestration mixins."""

from .semantic_cross_figure import SemanticCrossFigureMixin
from .semantic_enrichment import SemanticEnrichmentMixin
from .semantic_llm_enrich import SemanticLlmEnrichMixin
from .semantic_llm_extract import SemanticLlmExtractMixin
from .semantic_llm_hybrid import SemanticLlmHybridMixin
from .semantic_morphology import SemanticMorphologyMixin
from .semantic_region import SemanticRegionMixin
from .semantic_stages import SemanticStagesMixin


class SemanticMixin(
    SemanticEnrichmentMixin,
    SemanticMorphologyMixin,
    SemanticCrossFigureMixin,
    SemanticLlmExtractMixin,
    SemanticLlmHybridMixin,
    SemanticLlmEnrichMixin,
    SemanticRegionMixin,
    SemanticStagesMixin,
):
    """Composed semantic orchestration behavior used by RadiolarianPipeline."""
