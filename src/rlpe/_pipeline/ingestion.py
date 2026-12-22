"""Compatibility facade for ingestion and fallback mixins."""

from .ingestion_fallback import IngestionFallbackMixin
from .ingestion_grobid import IngestionGrobidMixin
from .ingestion_guards import IngestionGuardsMixin
from .ingestion_od import IngestionOdMixin
from .ingestion_od_dispatch import IngestionOdDispatchMixin
from .ingestion_od_tail import IngestionOdTailMixin
from .ingestion_od_work import IngestionOdWorkMixin


class IngestionMixin(
    IngestionGuardsMixin,
    IngestionOdMixin,
    IngestionOdWorkMixin,
    IngestionOdDispatchMixin,
    IngestionOdTailMixin,
    IngestionGrobidMixin,
    IngestionFallbackMixin,
):
    """Composed ingestion behavior used by RadiolarianPipeline."""
