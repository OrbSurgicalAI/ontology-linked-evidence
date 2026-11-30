"""CohortPredicate AST (v1): concept, and, or, restricted not, and exists."""
from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter, field_validator, model_validator

PRED_DEPTH_MAX = 8
PRED_LEAVES_MAX = 64
ExistsScope = Literal["assertion", "document"]
StatusValue = Literal["asserted", "negated", "hypothetical", "historical"]
ExperiencerValue = Literal["patient", "family"]


class ConceptFilters(BaseModel):
    model_config = {"extra": "forbid"}

    status: list[StatusValue] | None = None
    experiencer: list[ExperiencerValue] | None = None
    date_from: str | None = None
    date_to: str | None = None


class ConceptNode(BaseModel):
    model_config = {"extra": "forbid"}

    type: Literal["concept"] = "concept"
    phrase: str
    filters: ConceptFilters | None = None
    concept_ids: list[str] | None = None

    @field_validator("phrase")
    @classmethod
    def _phrase_nonempty(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("concept.phrase must be non-empty")
        return text


class AndNode(BaseModel):
    model_config = {"extra": "forbid"}

    type: Literal["and"] = "and"
    args: list[PredicateNode]

    @field_validator("args")
    @classmethod
    def _args_nonempty(cls, value: list[Any]) -> list[Any]:
        if not value:
            raise ValueError("and.args must be non-empty")
        if not any(not isinstance(item, NotNode) for item in value):
            raise ValueError("and requires at least one positive condition alongside not")
        return value


class OrNode(BaseModel):
    model_config = {"extra": "forbid"}

    type: Literal["or"] = "or"
    args: list[PredicateNode]

    @field_validator("args")
    @classmethod
    def _args_nonempty(cls, value: list[Any]) -> list[Any]:
        if not value:
            raise ValueError("or.args must be non-empty")
        return value


class NotNode(BaseModel):
    model_config = {"extra": "forbid"}

    type: Literal["not"] = "not"
    arg: PredicateNode


class ExistsNode(BaseModel):
    model_config = {"extra": "forbid"}

    type: Literal["exists"] = "exists"
    scope: ExistsScope
    where: PredicateNode


PredicateNode = Annotated[
    Union[ConceptNode, AndNode, OrNode, NotNode, ExistsNode],
    Field(discriminator="type"),
]


class PredicateDefaults(BaseModel):
    model_config = {"extra": "forbid"}

    status: list[StatusValue] | None = Field(default_factory=lambda: ["asserted"])
    experiencer: list[ExperiencerValue] | None = Field(default_factory=lambda: ["patient"])
    date_from: str | None = None
    date_to: str | None = None


class CohortPredicate(BaseModel):
    model_config = {"extra": "forbid"}

    version: Literal[1] = 1
    defaults: PredicateDefaults = Field(default_factory=PredicateDefaults)
    where: PredicateNode

    @model_validator(mode="after")
    def _limits_and_scopes(self) -> CohortPredicate:
        leaves = 0
        max_depth = 0

        def walk(
            node: PredicateNode,
            *,
            depth: int,
            bound: Literal["patient", "assertion", "document"],
            under_and: bool,
        ) -> None:
            nonlocal leaves, max_depth
            max_depth = max(max_depth, depth)
            if depth > PRED_DEPTH_MAX:
                raise ValueError(f"predicate depth exceeds {PRED_DEPTH_MAX}")
            if isinstance(node, ConceptNode):
                leaves += 1
                if leaves > PRED_LEAVES_MAX:
                    raise ValueError(f"predicate leaves exceed {PRED_LEAVES_MAX}")
                return
            if isinstance(node, NotNode):
                if not under_and:
                    raise ValueError("not must be nested under and with a positive condition")
                walk(node.arg, depth=depth + 1, bound=bound, under_and=False)
                return
            if isinstance(node, (AndNode, OrNode)):
                for child in node.args:
                    walk(
                        child,
                        depth=depth + 1,
                        bound=bound,
                        under_and=isinstance(node, AndNode),
                    )
                return
            if isinstance(node, ExistsNode):
                child_bound = node.scope
                if bound == "assertion":
                    raise ValueError("exists cannot nest under assertion scope")
                if bound == "document" and child_bound == "document":
                    raise ValueError("redundant exists(scope=document)")
                if bound == "document" and child_bound == "assertion":
                    raise ValueError("exists(assertion) under document scope is not supported")
                walk(node.where, depth=depth + 1, bound=child_bound, under_and=False)
                return
            raise TypeError(f"unknown predicate node {type(node)!r}")

        walk(self.where, depth=1, bound="patient", under_and=False)
        return self


AndNode.model_rebuild()
OrNode.model_rebuild()
NotNode.model_rebuild()
ExistsNode.model_rebuild()
CohortPredicate.model_rebuild()

_PREDICATE_ADAPTER: TypeAdapter[PredicateNode] = TypeAdapter(PredicateNode)
_ENVELOPE_ADAPTER: TypeAdapter[CohortPredicate] = TypeAdapter(CohortPredicate)


def parse_cohort_predicate(value: Any) -> CohortPredicate:
    if isinstance(value, CohortPredicate):
        return value
    if isinstance(value, dict) and "where" not in value and "type" in value:
        return CohortPredicate(where=_PREDICATE_ADAPTER.validate_python(value))
    return _ENVELOPE_ADAPTER.validate_python(value)
