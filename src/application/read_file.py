from pydantic import BaseModel
from typing import Optional
from huggingface_hub import HfApi
from fastmcp.utilities.logging import get_logger
from src.config import logging_config

logger = get_logger(__name__)
logger.setLevel(logging_config.log_level)


class ReadFileRequest(BaseModel):
    repo_id: str
    filename: str
    revision: str = "main"
    repo_type: str = "model"


class ReadFileResponse(BaseModel):
    content: str
    filename: str
    repo_id: str
    revision: str
    repo_type: str


class HuggingFaceReadFileInteractor:
    def __init__(self, token: Optional[str] = None):
        self._api = HfApi(token=token)

    def read_file(self, read_request: ReadFileRequest) -> ReadFileResponse:
        logger.debug("Read file request %s", read_request)

        try:
            # Read file content from HuggingFace repository
            content = self._api.hf_hub_download(
                repo_id=read_request.repo_id,
                filename=read_request.filename,
                revision=read_request.revision,
                repo_type=read_request.repo_type,
                local_dir=None,  # Don't save locally, just get the path
                local_dir_use_symlinks=False,
                cache_dir=None,  # Use default cache
                force_download=False,
                resume_download=True,
            )

            # Read the actual file content
            with open(content, "r", encoding="utf-8") as f:
                file_content = f.read()

            response = ReadFileResponse(
                content=file_content,
                filename=read_request.filename,
                repo_id=read_request.repo_id,
                revision=read_request.revision,
                repo_type=read_request.repo_type,
            )

            logger.debug(
                "Successfully read file %s from repo %s",
                read_request.filename,
                read_request.repo_id,
            )
            return response

        except Exception as e:
            logger.error(
                "Error reading file %s from repo %s: %s",
                read_request.filename,
                read_request.repo_id,
                str(e),
            )
            raise ValueError(
                f"Failed to read file '{read_request.filename}' from repository '{read_request.repo_id}': {str(e)}"
            )
