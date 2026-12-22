"""Compatibility facade for row finalization mixins."""

from .finalize_enrich import FinalizeEnrichMixin
from .finalize_filter import FinalizeFilterMixin
from .finalize_review import FinalizeReviewMixin


class FinalizeMixin(FinalizeFilterMixin, FinalizeEnrichMixin, FinalizeReviewMixin):
    """Composed finalization behavior used by RadiolarianPipeline."""
