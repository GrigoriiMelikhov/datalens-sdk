from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
import re
from uuid import uuid4

from typing_extensions import Self

from datalens_sdk.errors import DataLensValidationError

MAX_JOB_ID_LENGTH = 50


@dataclass(frozen=True, slots=True)
class LakehouseJobCreateSpec:
    config: Path
    name: str
    collection_id: str
    cloud_environment_id: str
    description: str | None = None


@dataclass(frozen=True, slots=True)
class JobFileDeclarations:
    inputs: tuple[str, ...] = ()
    modules: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class JobFileMetadata:
    path: str
    sha256: str
    size: int


@dataclass(frozen=True, slots=True)
class JobFilesMetadata:
    inputs: tuple[JobFileMetadata, ...] = ()
    modules: tuple[JobFileMetadata, ...] = ()


def required_string(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DataLensValidationError(f"{field} must be a non-empty string")
    return value


def validate_resource_id(value: str, field: str) -> str:
    required_string(value, field)
    if len(value) > MAX_JOB_ID_LENGTH:
        raise DataLensValidationError(f"{field} must be at most {MAX_JOB_ID_LENGTH} characters")
    return value


@dataclass(frozen=True, slots=True)
class LakehouseJobExecuteSpec:
    job_id: str
    compute_specifications: tuple[str, ...]
    arguments: Mapping[str, str] = field(repr=False)
    idempotency_key: str
    timeout: float

    @classmethod
    def create(
        cls,
        *,
        job_id: str,
        compute_specifications: Sequence[str] | None,
        arguments: Mapping[str, str] | None,
        idempotency_key: str | None,
        timeout: float,
    ) -> Self:
        validate_resource_id(job_id, "job_id")
        if idempotency_key is None:
            idempotency_key = str(uuid4())
        elif not isinstance(idempotency_key, str) or not re.fullmatch(
            r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}", idempotency_key
        ):
            raise DataLensValidationError("idempotency_key must be a UUID in 8-4-4-4-12 format")
        return cls(job_id, _specifications(compute_specifications), _arguments(arguments), idempotency_key, timeout)


def _specifications(values: Sequence[str] | None) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise DataLensValidationError("compute_specifications must be a sequence of strings")
    return tuple(required_string(item, "compute specification").strip() for item in values)


def _arguments(values: Mapping[str, str] | None) -> dict[str, str]:
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise DataLensValidationError("arguments must be a mapping of strings")
    result = {}
    for name, value in values.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise DataLensValidationError("Invalid Job argument name")
        result[name] = required_string(value, "argument value")
    return result
