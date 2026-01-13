import json
from pydantic import BaseModel
from typing import Optional, Dict, Any
from huggingface_hub import HfApi
from fastmcp.utilities.logging import get_logger
from src.config import logging_config

logger = get_logger(__name__)
logger.setLevel(logging_config.log_level)


class ReadConfigRequest(BaseModel):
    repo_id: str
    revision: str = "main"
    repo_type: str = "model"


class ReadConfigResponse(BaseModel):
    config: Dict[str, Any]
    filename: str
    repo_id: str
    revision: str
    repo_type: str


class HuggingFaceReadConfigInteractor:
    def __init__(self, token: Optional[str] = None):
        self._api = HfApi(token=token)

    def read_config(self, read_request: ReadConfigRequest) -> ReadConfigResponse:
        logger.debug("Read config request %s", read_request)

        try:
            # Read config.json file from HuggingFace repository
            config_path = self._api.hf_hub_download(
                repo_id=read_request.repo_id,
                filename="config.json",
                revision=read_request.revision,
                repo_type=read_request.repo_type,
                local_dir=None,  # Don't save locally, just get the path
                local_dir_use_symlinks=False,
                cache_dir=None,  # Use default cache
                force_download=False,
                resume_download=True,
            )

            # Read and parse the JSON config file
            with open(config_path, "r", encoding="utf-8") as f:
                config_content = json.load(f)

            response = ReadConfigResponse(
                config=config_content,
                filename="config.json",
                repo_id=read_request.repo_id,
                revision=read_request.revision,
                repo_type=read_request.repo_type,
            )

            logger.debug(
                "Successfully read config.json from repo %s", read_request.repo_id
            )
            return response

        except json.JSONDecodeError as e:
            logger.error(
                "Invalid JSON in config.json from repo %s: %s",
                read_request.repo_id,
                str(e),
            )
            raise ValueError(
                f"Invalid JSON in config.json from repository '{read_request.repo_id}': {str(e)}"
            )
        except Exception as e:
            logger.error(
                "Error reading config.json from repo %s: %s",
                read_request.repo_id,
                str(e),
            )
            raise ValueError(
                f"Failed to read config.json from repository '{read_request.repo_id}': {str(e)}"
            )
