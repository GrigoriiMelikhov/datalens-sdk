from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import os
from pathlib import Path
import time

from typing_extensions import Self

from datalens_sdk.domain.entry_location import EntryLocation, collection_id_from_location, resolve_entry_location
from datalens_sdk.domain.lakehouse_operation import LakehouseOperation, LakehouseTimestamp, _finite_number
from datalens_sdk.domain.ports import LakehouseJobOperations
from datalens_sdk.domain.specs.lakehouse_job import (
    LakehouseJobCreateSpec,
    LakehouseJobExecuteSpec,
    required_string,
    validate_resource_id,
)
from datalens_sdk.errors import (
    DataLensConfigurationError,
    DataLensError,
    DataLensValidationError,
    translate_invalid_response_error,
)

DEFAULT_JOB_READ_TIMEOUT = 30.0


@dataclass(frozen=True, slots=True)
class LakehouseJobCreated:
    job_id: str
    operation_id: str

    @classmethod
    def from_operation(cls, operation: LakehouseOperation) -> Self:
        return cls._result(operation, include_detail=False)

    @classmethod
    def _result(
        cls,
        operation: LakehouseOperation,
        *,
        include_detail: bool,
    ) -> Self:
        if operation.error is not None:
            detail = operation.error.message if include_detail else ""
            message = f"Job creation failed. {detail}" if detail else "Job creation failed"
            raise LakehouseJobCreationError(operation, message)
        job_id = (operation.response or {}).get("id")
        if not operation.done or not isinstance(job_id, str) or not job_id.strip():
            raise translate_invalid_response_error(
                operation="createLakehouseJob",
                reason=f"operation {operation.id!r} did not return a Job ID",
                operation_id=operation.id,
            )
        return cls(job_id=job_id, operation_id=operation.id)


class LakehouseJobCreationError(DataLensError):
    """The operation failed or polling stopped. Inspect operation.error for server details."""

    def __init__(
        self,
        operation: LakehouseOperation,
        message: str,
    ) -> None:
        self.operation = operation
        self.operation_id = operation.id
        self.operation_error_code = operation.error.code if operation.error else None
        super().__init__(f"{message} (operation {operation.id!r})")


def _instance_id(operation: LakehouseOperation) -> str | None:
    metadata = operation.metadata.get("metadata")
    value = metadata.get("id") if isinstance(metadata, Mapping) else None
    if not isinstance(value, str):
        return None
    return value.strip() or None


@dataclass(frozen=True, slots=True)
class LakehouseJobExecution:
    """An accepted launch. The JobInstance may still be running."""

    job_instance_id: str
    operation_id: str

    @staticmethod
    def ready(operation: LakehouseOperation) -> bool:
        return operation.done or operation.error is not None or _instance_id(operation) is not None

    @classmethod
    def from_operation(cls, operation: LakehouseOperation) -> Self:
        if operation.error is not None:
            raise LakehouseJobExecutionError(operation, "Job execution failed")
        instance_id = _instance_id(operation)
        if instance_id is None:
            raise LakehouseJobExecutionError(operation, "Missing JobInstance ID in Execute metadata")
        return cls(job_instance_id=instance_id, operation_id=operation.id)


class LakehouseJobExecutionError(DataLensError):
    """Execution failed or the SDK could not check an accepted operation."""

    def __init__(
        self,
        operation: LakehouseOperation | str,
        message: str,
    ) -> None:
        self.operation = operation if isinstance(operation, LakehouseOperation) else None
        self.operation_id = operation if isinstance(operation, str) else operation.id
        self.job_instance_id = _instance_id(self.operation) if self.operation else None
        error = self.operation.error if self.operation else None
        self.operation_error_code = error.code if error else None
        details = [f"operation {self.operation_id!r}"]
        if self.job_instance_id:
            details.append(f"JobInstance {self.job_instance_id!r}")
        if error:
            details.append(f"error code {error.code}")
        super().__init__(f"{message} ({', '.join(details)})")


class LakehouseJobSubmissionError(DataLensError):
    """The server may have accepted the launch. Reuse the key for the same request."""

    def __init__(self, idempotency_key: str) -> None:
        self.idempotency_key = idempotency_key
        super().__init__(
            f"Cannot confirm Job submission. Retry the same launch with idempotency_key={idempotency_key!r}"
        )


@dataclass(frozen=True, slots=True)
class LakehouseJobFile:
    path: str
    alias: str
    sha256: str
    size_bytes: int
    compression_type: str


@dataclass(frozen=True, slots=True)
class LakehouseJob:
    id: str
    name: str
    description: str
    collection_id: str
    cloud_environment_id: str
    created_by_id: str
    created_at: LakehouseTimestamp
    yaml_config: str = field(repr=False)
    files: tuple[LakehouseJobFile, ...]
    raw: Mapping[str, object] = field(repr=False)
    _operations: LakehouseJobOperations | None = field(default=None, repr=False, compare=False)

    def execute(
        self,
        *,
        compute_specifications: Sequence[str] | None = None,
        arguments: Mapping[str, str] | None = None,
        idempotency_key: str | None = None,
        timeout: float = 30.0,
    ) -> LakehouseJobExecution:
        """Launch this Job and wait only for its JobInstance ID."""
        if self._operations is None:
            raise DataLensConfigurationError("Lakehouse Job is not bound to client operations")
        return self._operations.execute_lakehouse_job(
            LakehouseJobExecuteSpec.create(
                job_id=self.id,
                compute_specifications=compute_specifications,
                arguments=arguments,
                idempotency_key=idempotency_key,
                timeout=timeout,
            )
        )

    def refresh(self, *, timeout: float = DEFAULT_JOB_READ_TIMEOUT) -> LakehouseJob:
        if self._operations is None:
            raise DataLensConfigurationError("Lakehouse Job is not bound to client operations")
        return self._operations.get_lakehouse_job(self.id, timeout=timeout)


@dataclass(frozen=True, slots=True)
class LakehouseJobListOptions:
    collection_id: str
    page_size: int
    page_token: str | None
    timeout: float

    @classmethod
    def create(
        cls,
        *,
        collection: EntryLocation | str,
        page_size: int,
        page_token: str | None,
        timeout: float,
    ) -> LakehouseJobListOptions:
        location = EntryLocation.collection(collection) if isinstance(collection, str) else collection
        resolved = resolve_entry_location(
            location=location, installation="yacloud", allowed_kinds={"collection"}, context="Lakehouse Job listing"
        )
        collection_id = validate_resource_id(collection_id_from_location(resolved) or "", "collection")
        if type(page_size) is not int or not 1 <= page_size <= 100:
            raise DataLensValidationError("page_size must be an integer between 1 and 100")
        if page_token is not None and not isinstance(page_token, str):
            raise DataLensValidationError("page_token must be a string")
        seconds = _finite_number(timeout, name="timeout", allow_zero=False)
        return cls(collection_id, page_size, page_token, seconds)


class LakehouseJobCreate:
    def __init__(
        self,
        *,
        installation: str,
        config: str | Path,
        name: str,
        location: EntryLocation,
        cloud_environment_id: str,
        operations: LakehouseJobOperations | None = None,
    ) -> None:
        resolved = resolve_entry_location(
            location=location, installation=installation, allowed_kinds={"collection"}, context="Lakehouse Job creation"
        )
        if not isinstance(config, (str, Path)) or not str(config).strip():
            raise DataLensValidationError("config must be a non-empty YAML file path")
        if os.path.basename(config) in ("", "."):
            raise DataLensValidationError("config must refer to a YAML file")
        self._spec = LakehouseJobCreateSpec(
            config=Path(config),
            name=required_string(name, "name"),
            collection_id=required_string(collection_id_from_location(resolved) or "", "collection ID"),
            cloud_environment_id=required_string(cloud_environment_id, "cloud_environment_id"),
        )
        self._operations = operations

    def description(self, value: str) -> Self:
        if not isinstance(value, str):
            raise DataLensValidationError("description must be a string")
        self._spec = replace(self._spec, description=value)
        return self

    def build(self, *, timeout: float = 600.0) -> LakehouseOperation:
        """Submit a new Job, uploading missing files, and return its operation."""
        return self._submit(timeout, wait=False)

    def _submit(
        self,
        timeout: float,
        *,
        wait: bool,
    ) -> LakehouseOperation:
        if self._operations is None:
            raise DataLensConfigurationError("Lakehouse Job creation is not bound to client operations")
        seconds = _finite_number(timeout, name="timeout", allow_zero=False)
        return self._operations.create_lakehouse_job(self._spec, deadline=time.monotonic() + seconds, wait=wait)

    def build_and_wait(self, *, timeout: float = 600.0) -> LakehouseJobCreated:
        """Submit and wait with a single time budget for file preparation, RPCs and uploads."""
        # Only the Job HTTP client filters the server message against request credentials.
        return LakehouseJobCreated._result(self._submit(timeout, wait=True), include_detail=True)
