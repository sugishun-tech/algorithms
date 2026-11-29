"""A reusable implementation of the five-step mathematical-modeling workflow."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from .exceptions import ValidationError


@dataclass(slots=True, frozen=True)
class Variable:
    """Named quantity used in a model."""

    name: str
    unit: str = ""
    description: str = ""


@dataclass(slots=True, frozen=True)
class Assumption:
    """Explicit modeling assumption that can later be stress-tested."""

    statement: str
    parameter: str | None = None
    baseline: float | None = None
    uncertainty: str = ""


@dataclass(slots=True)
class FiveStepStudy:
    """Stateful record of a mathematical-modeling study.

    The class deliberately separates the real-world question, selected approach,
    mathematical formulation, numerical result, and plain-language conclusion.
    That separation makes sensitivity and robustness checks easier to audit.
    """

    question: str
    variables: list[Variable]
    assumptions: list[Assumption]
    objective: str
    approach: str | None = None
    model: Any = None
    result: Any = None
    answer: str | None = None
    notes: list[str] = field(default_factory=list)

    def select(self, approach: str) -> "FiveStepStudy":
        if not approach.strip():
            raise ValidationError("approach must not be blank")
        self.approach = approach.strip()
        return self

    def formulate(self, model: Any) -> "FiveStepStudy":
        if self.approach is None:
            raise ValidationError("select an approach before formulating the model")
        self.model = model
        return self

    def solve(self, solver: Callable[[Any], Any]) -> "FiveStepStudy":
        if self.model is None:
            raise ValidationError("formulate the model before solving it")
        self.result = solver(self.model)
        return self

    def conclude(self, interpreter: str | Callable[[Any], str]) -> "FiveStepStudy":
        if self.result is None:
            raise ValidationError("solve the model before writing the conclusion")
        text = interpreter(self.result) if callable(interpreter) else interpreter
        if not str(text).strip():
            raise ValidationError("answer must not be blank")
        self.answer = str(text).strip()
        return self

    def add_note(self, note: str) -> "FiveStepStudy":
        if note.strip():
            self.notes.append(note.strip())
        return self

    def validate(self, *, complete: bool = False) -> None:
        if not self.question.strip() or not self.objective.strip():
            raise ValidationError("question and objective are required")
        names = [variable.name for variable in self.variables]
        if not names or len(set(names)) != len(names):
            raise ValidationError("variables must be nonempty and uniquely named")
        if complete and any(value is None for value in (self.approach, self.model, self.result, self.answer)):
            raise ValidationError("study is not complete")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["model"] = repr(self.model)
        payload["result"] = repr(self.result)
        return payload

    def to_markdown(self) -> str:
        """Render an audit-friendly report without assuming a notebook frontend."""

        variable_lines = "\n".join(
            f"- `{item.name}` ({item.unit or 'unitless'}): {item.description}" for item in self.variables
        )
        assumption_lines = "\n".join(f"- {item.statement}" for item in self.assumptions) or "- None"
        note_lines = "\n".join(f"- {item}" for item in self.notes) or "- None"
        return (
            f"# Modeling study\n\n"
            f"## 1. Ask the question\n\n{self.question}\n\n"
            f"**Objective:** {self.objective}\n\n"
            f"### Variables\n{variable_lines}\n\n"
            f"### Assumptions\n{assumption_lines}\n\n"
            f"## 2. Select the approach\n\n{self.approach or 'Not selected'}\n\n"
            f"## 3. Formulate the model\n\n`{self.model!r}`\n\n"
            f"## 4. Solve the model\n\n`{self.result!r}`\n\n"
            f"## 5. Answer the question\n\n{self.answer or 'Not answered'}\n\n"
            f"## Sensitivity and robustness notes\n{note_lines}\n"
        )
