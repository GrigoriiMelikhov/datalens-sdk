from __future__ import annotations

from collections.abc import Callable, Iterator
import time

from pydantic import ValidationError

from datalens_sdk._job_deadline import remaining
from datalens_sdk._job_http_limits import job_credential_scope
from datalens_sdk.api._job_files import PreparedFiles, Snapshot, prepare_files, read_config
from datalens_sdk.api.lakehouse_operation import LakehouseOperationService
from datalens_sdk.converter.lakehouse_job import (
    FileUpload,
    create_payload,
    execute_payload,
    file_declarations,
    file_uploads,
    get_payload,
    list_payload,
    parse_payload,
    to_job,
    to_job_page,
    upload_detail,
)
from datalens_sdk.converter.lakehouse_operation import LakehouseOperationConverter, LakehouseOperationDtoModule
from datalens_sdk.domain.lakehouse_job import (
    LakehouseJob,
    LakehouseJobCreationError,
    LakehouseJobExecution,
    LakehouseJobExecutionError,
    LakehouseJobListOptions,
    LakehouseJobSubmissionError,
)
from datalens_sdk.domain.lakehouse_operation import LakehouseOperation, _finite_number
from datalens_sdk.domain.navigation import Page, Pager
from datalens_sdk.domain.ports import LakehouseJobOperations
from datalens_sdk.domain.specs.lakehouse_job import (
    LakehouseJobCreateSpec,
    LakehouseJobExecuteSpec,
    validate_resource_id,
)
from datalens_sdk.errors import (
    DataLensError,
    DataLensJobTimeoutError,
    DataLensOperationTimeoutError,
    DataLensValidationError,
    InvalidResponseError,
    translate_invalid_response_error,
)
from datalens_sdk.lakehouse_job_http import JobRPC, LakehouseJobHTTPClient


class LakehouseJobAPI:
    def __init__(self, client: LakehouseJobHTTPClient) -> None:
        self._client = client

    def get(
        self,
        job_id: str,
        timeout: float,
    ) -> dict[str, object]:
        return self._read(JobRPC.GET, get_payload(job_id), timeout)

    def _read(
        self,
        rpc: JobRPC,
        payload: dict[str, object],
        timeout: float,
    ) -> dict[str, object]:
        with job_credential_scope():
            try:
                return self._client.call_rpc(rpc, payload, time.monotonic() + timeout)
            except TimeoutError:
                raise DataLensJobTimeoutError(f"{rpc.action} timed out") from None

    def list_page(
        self,
        options: LakehouseJobListOptions,
        page_token: str | None,
    ) -> dict[str, object]:
        return self._read(JobRPC.LIST, list_payload(options, page_token), options.timeout)

    def execute(
        self,
        payload: dict[str, object],
        deadline: float,
    ) -> dict[str, object]:
        return self._client.call_rpc(JobRPC.EXECUTE, payload, deadline)

    def parse(
        self,
        payload: dict[str, object],
        deadline: float,
    ) -> dict[str, object]:
        return self._client.call_rpc(JobRPC.PARSE, payload, deadline)

    def create(
        self,
        payload: dict[str, object],
        deadline: float,
    ) -> dict[str, object] | list[FileUpload]:
        uploads: list[FileUpload] = []

        def accept_uploads(status: int, body: object) -> bool:
            detail = upload_detail(status, body)
            if detail is None:
                return False
            uploads.extend(file_uploads(detail))
            return True

        operation = self._client.call_rpc(JobRPC.CREATE, payload, deadline, accept=accept_uploads)
        return uploads or operation

    def upload(
        self,
        instruction: FileUpload,
        snapshot: Snapshot,
        deadline: float,
    ) -> None:
        with snapshot.open_chunks(deadline) as chunks:
            self._client.upload(instruction, name=snapshot.name, size=snapshot.size, content=chunks, deadline=deadline)

    def poll(
        self,
        payload: dict[str, object],
        deadline: float,
    ) -> dict[str, object]:
        return self._client.call_rpc(JobRPC.POLL, payload, deadline)


class LakehouseJobService(LakehouseJobOperations):
    def __init__(
        self,
        *,
        api: LakehouseJobAPI,
        lakehouse_operations: LakehouseOperationService,
        dto_module: LakehouseOperationDtoModule | None = None,
    ) -> None:
        self._api = api
        self._operations = lakehouse_operations
        self._dto_module = dto_module

    def get_lakehouse_job(
        self,
        job_id: str,
        *,
        timeout: float,
    ) -> LakehouseJob:
        validate_resource_id(job_id, "by_id")
        seconds = _finite_number(timeout, name="timeout", allow_zero=False)
        return to_job(self._api.get(job_id, seconds), self, rpc_action=JobRPC.GET.action)

    def list_lakehouse_jobs(self, options: LakehouseJobListOptions) -> Pager[LakehouseJob]:
        def load() -> Iterator[Page[LakehouseJob]]:
            token = options.page_token
            seen: set[str] = set()
            while True:
                if token:
                    if token in seen:
                        raise translate_invalid_response_error(
                            operation=JobRPC.LIST.action, reason="pagination returned a repeated nextPageToken"
                        )
                    seen.add(token)
                page = to_job_page(self._api.list_page(options, token), self, rpc_action=JobRPC.LIST.action)
                yield page
                token = page.next_page_token
                if not token:
                    return

        return Pager(load)

    def execute_lakehouse_job(self, spec: LakehouseJobExecuteSpec) -> LakehouseJobExecution:
        seconds = _finite_number(spec.timeout, name="timeout", allow_zero=False)
        deadline = time.monotonic() + seconds
        with job_credential_scope():
            operation = self._execute(spec, deadline)
            result = self._wait(
                operation,
                deadline,
                ready=LakehouseJobExecution.ready,
                on_error=lambda op: LakehouseJobExecutionError(op, "Cannot check Job execution"),
            )
            return LakehouseJobExecution.from_operation(result)

    def _execute(
        self,
        spec: LakehouseJobExecuteSpec,
        deadline: float,
    ) -> LakehouseOperation:
        try:
            raw = self._api.execute(execute_payload(spec), deadline)
            return self._operation(raw, JobRPC.EXECUTE)
        except InvalidResponseError as exc:
            if exc.operation_id is not None:
                raise LakehouseJobExecutionError(exc.operation_id, "Invalid Execute operation") from exc
            raise LakehouseJobSubmissionError(spec.idempotency_key) from exc
        except TimeoutError:
            # Time expired between attempts with no possible acceptance (HTTP 429).
            raise DataLensJobTimeoutError("Lakehouse Job execution submission timed out") from None

    def _operation(
        self,
        raw: dict[str, object],
        rpc: JobRPC,
        *,
        expected_id: str | None = None,
    ) -> LakehouseOperation:
        operation_id = self._validate_operation_id(raw.get("id"), expected_id, rpc)
        try:
            return LakehouseOperationConverter.to_operation(
                raw, operations=self._operations, operation=rpc.action, dto_module=self._dto_module
            )
        except (ValidationError, InvalidResponseError):
            raise translate_invalid_response_error(
                operation=rpc.action, reason="invalid operation", operation_id=operation_id
            ) from None

    @staticmethod
    def _validate_operation_id(
        operation_id: object,
        expected_id: str | None,
        rpc: JobRPC,
    ) -> str:
        if not isinstance(operation_id, str) or not operation_id.strip():
            raise translate_invalid_response_error(
                operation=rpc.action, reason="missing operation ID", operation_id=expected_id
            )
        if expected_id is not None and operation_id != expected_id:
            raise translate_invalid_response_error(
                operation=rpc.action,
                reason="response ID does not match requested operation ID",
                operation_id=expected_id,
            )
        return operation_id

    def _wait(
        self,
        operation: LakehouseOperation,
        deadline: float,
        *,
        ready: Callable[[LakehouseOperation], bool],
        on_error: Callable[[LakehouseOperation], DataLensError],
    ) -> LakehouseOperation:
        timeout = max(0.0, deadline - time.monotonic())
        try:
            while not ready(operation):
                time.sleep(min(1.0, remaining(deadline)))
                operation = self._poll(operation.id, deadline)
        except TimeoutError as exc:
            raise DataLensOperationTimeoutError(
                operation_id=operation.id, timeout=timeout, last_operation=operation
            ) from exc
        except Exception as exc:
            # Custom error transformers may return exceptions outside the SDK hierarchy.
            raise on_error(operation) from exc
        return operation

    def _poll(
        self,
        operation_id: str,
        deadline: float,
    ) -> LakehouseOperation:
        try:
            dto = LakehouseOperationConverter.from_domain_get(operation_id, dto_module=self._dto_module)
        except ValidationError:
            raise translate_invalid_response_error(
                operation="getLakehouseOperation", reason="invalid operation ID"
            ) from None
        return self._operation(self._api.poll(dto.to_payload(), deadline), JobRPC.POLL, expected_id=operation_id)

    def create_lakehouse_job(
        self,
        spec: LakehouseJobCreateSpec,
        *,
        deadline: float,
        wait: bool,
    ) -> LakehouseOperation:
        with job_credential_scope():
            try:
                operation = self._create(spec, deadline)
            except TimeoutError:
                raise DataLensJobTimeoutError("Lakehouse Job submission timed out") from None
            if not wait:
                return operation
            return self._wait(
                operation,
                deadline,
                ready=lambda op: op.done,
                on_error=lambda op: LakehouseJobCreationError(op, "Cannot check Job creation"),
            )

    def _create(
        self,
        spec: LakehouseJobCreateSpec,
        deadline: float,
    ) -> LakehouseOperation:
        remaining(deadline)
        try:
            root_info = spec.config.parent.stat()
        except OSError as exc:
            raise DataLensValidationError("Cannot access the YAML directory") from exc
        config = read_config(spec.config)
        declarations = file_declarations(self._api.parse(parse_payload(config), deadline))
        with prepare_files(spec.config.parent, declarations, deadline, root_info=root_info) as files:
            payload = create_payload(spec, config, files.metadata)
            raw = self._submit(payload, files, deadline)
        return self._operation(raw, JobRPC.CREATE)

    def _submit(
        self,
        payload: dict[str, object],
        files: PreparedFiles,
        deadline: float,
    ) -> dict[str, object]:
        result = self._api.create(payload, deadline)
        if isinstance(result, dict):
            return result
        for instruction in result:
            self._upload(instruction, files, deadline)
        result = self._api.create(payload, deadline)
        if isinstance(result, list):
            raise DataLensError("Lakehouse still requires files after upload")
        return result

    def _upload(
        self,
        instruction: FileUpload,
        files: PreparedFiles,
        deadline: float,
    ) -> None:
        snapshot = files.find_by_sha256(instruction.sha256)
        if snapshot is None:
            raise translate_invalid_response_error(operation="createLakehouseJob", reason="unknown file SHA-256")
        self._api.upload(instruction, snapshot, deadline)
