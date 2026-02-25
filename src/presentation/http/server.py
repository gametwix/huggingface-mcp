import os

from fastmcp import FastMCP
from fastmcp.server.dependencies import get_http_headers
from fastmcp.dependencies import Depends
from fastmcp.utilities.logging import get_logger

from src.application.search_model import (
    ModelSearchRequest,
    HuggingFaceSearchModelInteractor,
    ModelSearchResponse,
)
from src.application.model_info import (
    ModelInfoRequest,
    HuggingFaceModelInfoInteractor,
    ModelInfoResponse,
)
from src.application.read_file import (
    ReadFileRequest,
    HuggingFaceReadFileInteractor,
    ReadFileResponse,
)
from src.application.read_config import (
    ReadConfigRequest,
    HuggingFaceReadConfigInteractor,
    ReadConfigResponse,
)
from src.config import logging_config

logger = get_logger(__name__)
logger.setLevel(logging_config.log_level)
logger.info("Loggoing level: %s", logging_config.log_level)


mcp = FastMCP("HuggingFace MCP Server")


@mcp.tool
def search_model(
    search: str, headers: dict = Depends(get_http_headers)
) -> ModelSearchResponse:
    """
    Search for models on HuggingFace Hub using a query string.

    This tool allows you to search for models, datasets, and spaces on the HuggingFace Hub.
    The search returns a list of matching repositories with their metadata including
    model names, authors, downloads, likes, and other relevant information.

    Args:
        search: The search query string to find models. Can include keywords, model names,
               or any text that might appear in model descriptions or metadata.
        headers: HTTP headers containing authentication information. The 'hf-token' header
                can be used to provide a HuggingFace API token for accessing private models
               or for higher rate limits.

    Returns:
        ModelSearchResponse: A response object containing the search results with model
        information including repository IDs, names, authors, and metadata.
    """
    token = headers.get("hf-token", None)
    logger.debug("Token %s", token)
    interactor = HuggingFaceSearchModelInteractor(token=token)
    search_request = ModelSearchRequest(search=search)
    search_response = interactor.search_model(search_request)
    return search_response


@mcp.tool
def get_model_info(
    repo_id: str, revision: str = "main", headers: dict = Depends(get_http_headers)
) -> ModelInfoResponse:
    """
    Get detailed information about a specific model from HuggingFace Hub.

    This tool retrieves comprehensive metadata about a model repository including
    model configuration, files, tags, author information, and other relevant details.
    Useful for understanding model capabilities, architecture, and usage requirements.

    Args:
        repo_id: The repository identifier in the format 'username/model-name' or 'organization/model-name'.
                This uniquely identifies the model on HuggingFace Hub.
        revision: The specific version or commit hash to retrieve. Defaults to 'main' branch.
                 Can be a branch name, tag, or commit hash to access specific model versions.
        headers: HTTP headers containing authentication information. The 'hf-token' header
                can be used to provide a HuggingFace API token for accessing private models.

    Returns:
        ModelInfoResponse: A response object containing detailed model information including
        configuration, file list, metadata, tags, and repository details.
    """
    token = headers.get("hf-token", None)

    interactor = HuggingFaceModelInfoInteractor(token=token)
    model_info_request = ModelInfoRequest(repo_id=repo_id, revision=revision)
    model_info_response = interactor.search_model(model_info_request)
    return model_info_response


@mcp.tool
def read_file(
    repo_id: str,
    filename: str,
    revision: str = "main",
    repo_type: str = "model",
    headers: dict = Depends(get_http_headers),
) -> ReadFileResponse:
    """
    Read a specific file from a HuggingFace repository.

    This tool allows you to access and read the contents of any file within a HuggingFace
    repository, including model files, configuration files, documentation, and other assets.
    Useful for examining model configurations, code, weights, and other repository contents.

    Args:
        repo_id: The repository identifier in the format 'username/model-name' or 'organization/model-name'.
                This uniquely identifies the repository on HuggingFace Hub.
        filename: The name of the file to read within the repository. Can include subdirectories
                 (e.g., 'config.json', 'pytorch_model.bin', 'README.md', 'src/model.py').
        revision: The specific version or commit hash to retrieve the file from. Defaults to 'main' branch.
                 Can be a branch name, tag, or commit hash to access specific file versions.
        repo_type: The type of repository. Defaults to 'model'. Can be 'model', 'dataset', or 'space'
                  depending on the repository type you're accessing.
        headers: HTTP headers containing authentication information. The 'hf-token' header
                can be used to provide a HuggingFace API token for accessing private repositories.

    Returns:
        ReadFileResponse: A response object containing the file content as a string, along with
        metadata about the file including its size and encoding information.
    """
    token = headers.get("hf-token", None)
    logger.debug("Token %s", token)

    interactor = HuggingFaceReadFileInteractor(token=token)
    read_request = ReadFileRequest(
        repo_id=repo_id, filename=filename, revision=revision, repo_type=repo_type
    )
    read_response = interactor.read_file(read_request)
    return read_response


@mcp.tool
def read_config_json(
    repo_id: str,
    revision: str = "main",
    repo_type: str = "model",
    headers: dict = Depends(get_http_headers),
) -> ReadFileResponse:
    """
    Read the raw config.json file from a HuggingFace repository.

    This tool specifically reads the config.json file from a model repository, which contains
    the model's configuration parameters, architecture details, and metadata. The content is
    returned as raw JSON text, which can be useful for examining the exact configuration format.

    Args:
        repo_id: The repository identifier in the format 'username/model-name' or 'organization/model-name'.
                This uniquely identifies the model repository on HuggingFace Hub.
        revision: The specific version or commit hash to retrieve the config from. Defaults to 'main' branch.
                 Can be a branch name, tag, or commit hash to access specific config versions.
        repo_type: The type of repository. Defaults to 'model'. Can be 'model', 'dataset', or 'space'
                  depending on the repository type you're accessing.
        headers: HTTP headers containing authentication information. The 'hf-token' header
                can be used to provide a HuggingFace API token for accessing private repositories.

    Returns:
        ReadFileResponse: A response object containing the raw config.json file content as a string.
        This includes the complete JSON configuration without parsing, preserving the original format.
    """
    token = headers.get("hf-token", None)
    logger.debug("Token %s", token)

    interactor = HuggingFaceReadFileInteractor(token=token)
    read_request = ReadFileRequest(
        repo_id=repo_id, filename="config.json", revision=revision, repo_type=repo_type
    )
    read_response = interactor.read_file(read_request)
    return read_response


@mcp.tool
def read_config(
    repo_id: str,
    revision: str = "main",
    repo_type: str = "model",
    headers: dict = Depends(get_http_headers),
) -> ReadConfigResponse:
    """
    Read and parse the config.json file from a HuggingFace repository.

    This tool reads the config.json file from a model repository and parses it into a structured
    format. The config.json file contains essential model information including architecture type,
    hyperparameters, model dimensions, and other configuration settings. This is particularly useful
    for understanding model specifications and compatibility requirements.

    Args:
        repo_id: The repository identifier in the format 'username/model-name' or 'organization/model-name'.
                This uniquely identifies the model repository on HuggingFace Hub.
        revision: The specific version or commit hash to retrieve the config from. Defaults to 'main' branch.
                 Can be a branch name, tag, or commit hash to access specific config versions.
        repo_type: The type of repository. Defaults to 'model'. Can be 'model', 'dataset', or 'space'
                  depending on the repository type you're accessing.
        headers: HTTP headers containing authentication information. The 'hf-token' header
                can be used to provide a HuggingFace API token for accessing private repositories.

    Returns:
        ReadConfigResponse: A response object containing the parsed JSON content of the config.json file
        as a structured dictionary. This includes model architecture, hyperparameters, and other
        configuration metadata in an easily accessible format.
    """
    token = headers.get("hf-token", None)
    logger.debug("Token %s", token)

    interactor = HuggingFaceReadConfigInteractor(token=token)
    config_request = ReadConfigRequest(
        repo_id=repo_id, revision=revision, repo_type=repo_type
    )
    config_response = interactor.read_config(config_request)
    return config_response


def main() -> None:
    """Start MCP server with transport configurable via environment variables."""
    transport = os.getenv("MCP_TRANSPORT", "stdio")
    port = int(os.getenv("MCP_PORT", "8000"))

    if transport in {"http", "streamable-http", "sse"}:
        mcp.run(transport=transport, port=port)
        return

    mcp.run(transport=transport)


if __name__ == "__main__":
    main()
