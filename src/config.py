from pydantic_settings import BaseSettings
from pydantic import ConfigDict


class LoggingConfig(BaseSettings):
    """Logging configuration using Pydantic settings"""

    log_level: str = "INFO"

    model_config = ConfigDict(env_file=".env", extra="ignore")


class SearchConfig(BaseSettings):
    """Search configuration using Pydantic settings"""

    search_limit: int = 10

    model_config = ConfigDict(env_file=".env", extra="ignore")


logging_config = LoggingConfig()
search_config = SearchConfig()
