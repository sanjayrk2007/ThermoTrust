"""C13 shadow backup. No policy, telemetry, actuator or evaluator dependency."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class RecordedSchedule:
    """C03 no-override semantics, represented by an external synthetic schedule."""

    values_k: tuple[float, ...]

    def __post_init__(self):
        if not isinstance(self.values_k, tuple) or not self.values_k or any(
            type(x) not in (int, float) or not isfinite(x) or x <= 0
            for x in self.values_k
        ):
            raise ValueError("Expected a finite, positive schedule in kelvin")

    def at(self, step: int) -> float:
        if type(step) is not int or not 0 <= step < len(self.values_k):
            raise IndexError("Missing schedule step")
        return self.values_k[step]
