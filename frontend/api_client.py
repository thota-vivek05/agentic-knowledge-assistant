
from typing import Any, Literal
from urllib.parse import quote

import requests

from frontend.config import (
    API_BASE_URL,
    CONNECT_TIMEOUT,
    HEALTH_TIMEOUT,
    DOCUMENT_TIMEOUT,
    QUERY_TIMEOUT,
    MAX_UPLOAD_SIZE_BYTES,
    MAX_QUESTION_LENGTH,
)


class APIClientError(Exception):

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        request_id: str | None = None,
    ):

        super().__init__(message)

        self.message = message
        self.status_code = status_code
        self.request_id = request_id


class APIClient:

    def __init__(
        self,
        base_url: str = API_BASE_URL,
    ):

        self.base_url = base_url.rstrip("/")


    def _request(
        self,
        method: str,
        endpoint: str,
        timeout: int = HEALTH_TIMEOUT,
        **kwargs,
    ) -> dict[str, Any]:

        url = f"{self.base_url}{endpoint}"

        try:

            response = requests.request(
                method=method,
                url=url,
                timeout=(
                    CONNECT_TIMEOUT,
                    timeout,
                ),
                **kwargs,
            )

        except requests.exceptions.Timeout as exc:

            raise APIClientError(
                "The backend request timed out. "
                "Please try again later."
            ) from exc

        except requests.exceptions.ConnectionError as exc:

            raise APIClientError(
                "Cannot connect to the backend. "
                "Make sure FastAPI is running."
            ) from exc

        except requests.exceptions.RequestException as exc:

            raise APIClientError(
                "An error occurred while communicating "
                "with the backend."
            ) from exc

        request_id = response.headers.get(
            "X-Request-ID"
        )

        try:

            data = response.json()

        except ValueError as exc:

            raise APIClientError(
                "The backend returned an invalid response.",
                status_code=response.status_code,
                request_id=request_id,
            ) from exc

        if not isinstance(data, dict):

            raise APIClientError(
                "Unexpected backend response format.",
                status_code=response.status_code,
                request_id=request_id,
            )

        if not response.ok:

            detail = data.get(
                "detail",
                "Backend request failed.",
            )

            if not isinstance(detail, str):

                detail = "Backend request failed."

            validation_errors = data.get(
                "validation_errors",
                [],
            )

            if isinstance(validation_errors, list):

                messages = [
                    issue.get("message", "")
                    for issue in validation_errors
                    if isinstance(issue, dict)
                    and isinstance(
                        issue.get("message"),
                        str,
                    )
                ]

                if messages:

                    detail += " " + "; ".join(
                        messages
                    )

            raise APIClientError(
                message=detail,
                status_code=response.status_code,
                request_id=(
                    request_id
                    or data.get("request_id")
                ),
            )

        return data


    # --------------------------------------------------
    # General endpoint
    # --------------------------------------------------

    def get_root(self) -> dict:

        return self._request(
            method="GET",
            endpoint="/",
        )


    # --------------------------------------------------
    # Health endpoints
    # --------------------------------------------------

    def get_health(self) -> dict:

        return self._request(
            method="GET",
            endpoint="/health",
        )


    def get_liveness(self) -> dict:

        return self._request(
            method="GET",
            endpoint="/health/live",
        )


    def get_readiness(self) -> dict:

        return self._request(
            method="GET",
            endpoint="/health/ready",
        )


    # --------------------------------------------------
    # Document endpoints
    # --------------------------------------------------

    def upload_document(
        self,
        filename: str,
        content: bytes,
        content_type: str = "application/octet-stream",
    ) -> dict:

        if not filename.strip():

            raise APIClientError(
                "Filename must not be empty."
            )

        if not content:

            raise APIClientError(
                "The selected file is empty."
            )

        if len(content) > MAX_UPLOAD_SIZE_BYTES:

            raise APIClientError(
                "The selected file exceeds "
                "the 50 MiB upload limit."
            )

        files = {
            "file": (
                filename,
                content,
                content_type,
            )
        }

        return self._request(
            method="POST",
            endpoint="/documents/upload",
            timeout=DOCUMENT_TIMEOUT,
            files=files,
        )


    def list_documents(self) -> dict:

        return self._request(
            method="GET",
            endpoint="/documents",
        )


    def delete_document(
        self,
        source: str,
    ) -> dict:

        if not source.strip():

            raise APIClientError(
                "Document source must not be empty."
            )

        encoded_source = quote(
            source,
            safe="",
        )

        return self._request(
            method="DELETE",
            endpoint=f"/documents/{encoded_source}",
            timeout=DOCUMENT_TIMEOUT,
        )


    # --------------------------------------------------
    # Query endpoints
    # --------------------------------------------------

    def query(
        self,
        question: str,
        pipeline: Literal[
            "baseline",
            "corrective",
        ] = "corrective",
    ) -> dict:

        question = question.strip()

        if not question:

            raise APIClientError(
                "Question must not be empty."
            )

        if len(question) > MAX_QUESTION_LENGTH:

            raise APIClientError(
                "Question exceeds the maximum "
                "length of 2000 characters."
            )

        if pipeline not in {
            "baseline",
            "corrective",
        }:

            raise APIClientError(
                "Invalid RAG pipeline."
            )

        return self._request(
            method="POST",
            endpoint=f"/query/{pipeline}",
            timeout=QUERY_TIMEOUT,
            json={
                "question": question,
            },
        )


    def query_baseline(
        self,
        question: str,
    ) -> dict:

        return self.query(
            question=question,
            pipeline="baseline",
        )


    def query_corrective(
        self,
        question: str,
    ) -> dict:

        return self.query(
            question=question,
            pipeline="corrective",
        )
