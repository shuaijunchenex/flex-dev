"""Select the server-side update schedule independently of front synchronization."""

from .rear_state import RearStateStore


class RearUpdateFactory:
    @staticmethod
    def create(mode, model, optimizer, aggregator, *, aggregate_buffers=True):
        match mode:
            case "shared":
                return RearStateStore(model, optimizer, mode=mode)
            case "weighted_gradient":
                from .methods._rear_update_weighted_gradient import WeightedGradientRear
                return WeightedGradientRear(model, optimizer, aggregator, aggregate_buffers=aggregate_buffers)
            case "author_average":
                from .methods._rear_update_author_average import AuthorRear
                return AuthorRear(model, optimizer, aggregator)
            case _:
                raise ValueError(f"Unsupported rear update mode: {mode}")
