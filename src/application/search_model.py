from pydantic import BaseModel
from typing import Optional, Literal, List
from huggingface_hub import HfApi
from fastmcp.utilities.logging import get_logger
from src.config import logging_config, search_config

logger = get_logger(__name__)
logger.setLevel(logging_config.log_level)
logger.info("Search limit: %s", search_config.search_limit)


class ModelSearchRequest(BaseModel):
    filter: Optional[str] = None
    author: Optional[str] = None
    search: Optional[str] = None
    pipeline_tag: Optional[str] = None
    limit: int = search_config.search_limit


class ModelSearchInfo(BaseModel):
    id: str
    library_name: Optional[str] = None
    tags: List[str] = []
    pipeline_tag: Optional[str] = None


class ModelSearchResponse(BaseModel):
    models: List[ModelSearchInfo]


class HuggingFaceSearchModelInteractor:
    def __init__(self, token: Optional[str] = None):
        self._api = HfApi(token=token)

    def search_model(self, search_request: ModelSearchRequest):
        logger.debug("Search %s", search_request)
        response = self._api.list_models(
            filter=search_request.filter,
            author=search_request.author,
            search=search_request.search,
            pipeline_tag=search_request.pipeline_tag,
            limit=search_request.limit,
        )
        search_response = ModelSearchResponse(models=[])

        for model_info in response:
            logger.debug("Find model %s", model_info)
            model = ModelSearchInfo(
                id=model_info.id,
                library_name=model_info.library_name,
                tags=model_info.tags,
                pipeline_tag=model_info.pipeline_tag,
            )
            search_response.models.append(model)

        logger.debug("Return response %s", search_response)
        return search_response
