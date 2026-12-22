"""Compatibility facade for pipeline runtime behavior."""

from .runtime_init import RuntimeInitMixin
from .runtime_lifecycle import RuntimeLifecycleMixin
from .runtime_services import RuntimeServicesMixin
from .runtime_streaming import RuntimeStreamingMixin


class RuntimeMixin(
    RuntimeServicesMixin, RuntimeInitMixin, RuntimeStreamingMixin, RuntimeLifecycleMixin
):
    """Composed runtime behavior used by RadiolarianPipeline."""
