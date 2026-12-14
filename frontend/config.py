
import os

from dotenv import load_dotenv


load_dotenv()


APP_TITLE = "Agentic Knowledge Assistant"

APP_ICON = "📚"

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000",
).rstrip("/")


CONNECT_TIMEOUT = 5
HEALTH_TIMEOUT = 10
DOCUMENT_TIMEOUT = 300
QUERY_TIMEOUT = 120


MAX_UPLOAD_SIZE_MB = 50

MAX_UPLOAD_SIZE_BYTES = (
    MAX_UPLOAD_SIZE_MB * 1024 * 1024
)

MAX_QUESTION_LENGTH = 2000


SUPPORTED_FILE_TYPES = [
    "pdf",
    "png",
    "jpg",
    "jpeg",
]


PIPELINES = {
    "Baseline RAG": "baseline",
    "Corrective RAG": "corrective",
    "Compare both pipelines": "compare",
}


DEFAULT_PIPELINE = "Corrective RAG"

import os

from dotenv import load_dotenv


load_dotenv()


APP_TITLE = "Agentic Knowledge Assistant"

APP_ICON = "📚"

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000",
).rstrip("/")


CONNECT_TIMEOUT = 5
HEALTH_TIMEOUT = 10
DOCUMENT_TIMEOUT = 300
QUERY_TIMEOUT = 120


MAX_UPLOAD_SIZE_MB = 50

MAX_UPLOAD_SIZE_BYTES = (
    MAX_UPLOAD_SIZE_MB * 1024 * 1024
)

MAX_QUESTION_LENGTH = 2000


SUPPORTED_FILE_TYPES = [
    "pdf",
    "png",
    "jpg",
    "jpeg",
]


PIPELINES = {
    "Baseline RAG": "baseline",
    "Corrective RAG": "corrective",
    "Compare both pipelines": "compare",
}


DEFAULT_PIPELINE = "Corrective RAG"
