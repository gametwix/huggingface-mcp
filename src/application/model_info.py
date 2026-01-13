from pydantic import BaseModel
from typing import Optional, Literal, List, Dict, Any
from datetime import datetime
from huggingface_hub import HfApi, ModelInfo
from fastmcp.utilities.logging import get_logger
from src.config import logging_config, search_config

logger = get_logger(__name__)
logger.setLevel(logging_config.log_level)


# Вспомогательные классы для вложенных структур
class BlobLfsInfo(BaseModel):
    size: int
    sha256: str
    pointer_size: int


class BlobSecurityInfo(BaseModel):
    safe: bool
    status: str
    av_scan: Optional[dict] = None
    pickle_import_scan: Optional[dict] = None


class TransformersInfo(BaseModel):
    auto_model: str
    custom_class: Optional[str] = None
    pipeline_tag: Optional[str] = None
    processor: Optional[str] = None


class SafeTensorsInfo(BaseModel):
    parameters: Dict[str, int]
    total: int


class RepoSibling(BaseModel):
    rfilename: str
    size: Optional[int] = None
    blob_id: Optional[str] = None
    lfs: Optional[BlobLfsInfo] = None


class ModelCardData(BaseModel):
    # ModelCardData содержит много полей, но основные:
    language: Optional[List[str]] = None
    license: Optional[str] = None
    tags: Optional[List[str]] = None
    datasets: Optional[List[str]] = None
    metrics: Optional[List[str]] = None
    # и другие поля...


class ModelInfoResponse(BaseModel):
    # Основные поля модели
    id: str
    author: Optional[str] = None
    sha: Optional[str] = None
    created_at: Optional[datetime] = None
    last_modified: Optional[datetime] = None
    private: Optional[bool] = None
    disabled: Optional[bool] = None
    downloads: Optional[int] = None
    downloads_all_time: Optional[int] = None
    gated: Optional[Literal["auto", "manual", False]] = None
    gguf: Optional[dict] = None
    inference: Optional[Literal["warm"]] = None
    likes: Optional[int] = None
    library_name: Optional[str] = None
    tags: Optional[List[str]] = None
    pipeline_tag: Optional[str] = None
    mask_token: Optional[str] = None
    card_data: Optional[ModelCardData] = None
    widget_data: Optional[Any] = None
    model_index: Optional[dict] = None
    config: Optional[dict] = None
    transformers_info: Optional[TransformersInfo] = None
    trending_score: Optional[int] = None
    siblings: Optional[List[RepoSibling]] = None
    spaces: Optional[List[str]] = None
    safetensors: Optional[SafeTensorsInfo] = None
    security_repo_status: Optional[dict] = None


class ModelInfoRequest(BaseModel):
    repo_id: str
    revision: str = ("main",)


class HuggingFaceModelInfoInteractor:
    def __init__(self, token: Optional[str] = None):
        self._api = HfApi(token=token)

    def search_model(self, model_info_request: ModelInfoRequest) -> ModelInfoResponse:
        logger.debug("Model info request %s", model_info_request)
        response = self._api.model_info(
            repo_id=model_info_request.repo_id,
            revision=model_info_request.revision,
            files_metadata=True,
        )

        # Конвертируем card_data если он существует
        card_data = None
        if response.card_data:
            card_data = ModelCardData(
                language=getattr(response.card_data, "language", None),
                license=getattr(response.card_data, "license", None),
                tags=getattr(response.card_data, "tags", None),
                datasets=getattr(response.card_data, "datasets", None),
                metrics=getattr(response.card_data, "metrics", None),
            )

        # Конвертируем siblings если они существуют
        siblings = None
        if response.siblings:
            siblings = []
            for sibling in response.siblings:
                # Конвертируем LFS информацию если она существует
                lfs = None
                if hasattr(sibling, "lfs") and sibling.lfs:
                    lfs = BlobLfsInfo(
                        size=getattr(sibling.lfs, "size", 0),
                        sha256=getattr(sibling.lfs, "sha256", ""),
                        pointer_size=getattr(sibling.lfs, "pointer_size", 0),
                    )

                repo_sibling = RepoSibling(
                    rfilename=getattr(sibling, "rfilename", ""),
                    size=getattr(sibling, "size", None),
                    blob_id=getattr(sibling, "blob_id", None),
                    lfs=lfs,
                )
                siblings.append(repo_sibling)

        # Конвертируем transformers_info если он существует
        transformers_info = None
        if response.transformers_info:
            transformers_info = TransformersInfo(
                auto_model=getattr(response.transformers_info, "auto_model", ""),
                custom_class=getattr(response.transformers_info, "custom_class", None),
                pipeline_tag=getattr(response.transformers_info, "pipeline_tag", None),
                processor=getattr(response.transformers_info, "processor", None),
            )

        # Конвертируем safetensors если он существует
        safetensors = None
        if response.safetensors:
            safetensors = SafeTensorsInfo(
                parameters=getattr(response.safetensors, "parameters", {}),
                total=getattr(response.safetensors, "total", 0),
            )

        # Конвертируем ModelInfo в ModelInfoResponse
        model_info_response = ModelInfoResponse(
            id=response.id,
            author=response.author,
            sha=response.sha,
            created_at=response.created_at,
            last_modified=response.last_modified,
            private=response.private,
            disabled=response.disabled,
            downloads=response.downloads,
            downloads_all_time=response.downloads_all_time,
            gated=response.gated,
            gguf=response.gguf,
            inference=response.inference,
            likes=response.likes,
            library_name=response.library_name,
            tags=response.tags,
            pipeline_tag=response.pipeline_tag,
            mask_token=response.mask_token,
            card_data=card_data,
            widget_data=response.widget_data,
            model_index=response.model_index,
            config=response.config,
            transformers_info=transformers_info,
            trending_score=response.trending_score,
            siblings=siblings,
            spaces=response.spaces,
            safetensors=safetensors,
            security_repo_status=response.security_repo_status,
        )

        logger.debug("Return ModelInfoResponse %s", model_info_response)
        return model_info_response
