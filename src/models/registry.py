"""Small helpers around the MLflow Model Registry.

Every training run registers a new version of the model. The one the API
actually uses is whichever version has the "production" alias, and the API
loads it with models:/<name>@production. Promoting a model just means moving
that alias to another version, so rolling back is the same command.

Promote (or roll back to) a version by hand:
    uv run python -m src.models.registry 3
"""

import os
import sys
from datetime import UTC, datetime

from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

DEFAULT_MODEL_NAME = "flight_delay_model"
PRODUCTION_ALIAS = "production"


def model_env_name() -> str:
    """Model name from MLFLOW_MODEL_NAME, or our default if it isn't set."""
    return os.getenv("MLFLOW_MODEL_NAME") or DEFAULT_MODEL_NAME


def production_model_uri(model_name: str | None = None) -> str:
    """The address the API loads the model from. It always points at production."""
    return f"models:/{model_name or model_env_name()}@{PRODUCTION_ALIAS}"


def current_production_version(
    model_name: str, client: MlflowClient | None = None
) -> ModelVersion | None:
    """The version currently in production, or None if nothing was promoted yet."""
    client = client or MlflowClient()
    try:
        return client.get_model_version_by_alias(model_name, PRODUCTION_ALIAS)
    except MlflowException:
        return None


def promote_to_production(
    model_name: str, version: str, client: MlflowClient | None = None
) -> ModelVersion:
    """Make `version` the production model. The previous one simply loses the alias."""
    client = client or MlflowClient()
    version = str(version)
    previous = current_production_version(model_name, client)

    client.set_registered_model_alias(model_name, PRODUCTION_ALIAS, version)

    # A couple of tags so the MLflow UI shows when it was promoted and what it replaced
    client.set_model_version_tag(
        model_name, version, "promoted_at", datetime.now(UTC).isoformat()
    )
    if previous and str(previous.version) != version:
        client.set_model_version_tag(
            model_name, version, "previous_production_version", str(previous.version)
        )
    return client.get_model_version(model_name, version)


if __name__ == "__main__":
    load_dotenv()
    if len(sys.argv) != 2:
        sys.exit("usage: python -m src.models.registry <version>")
    promoted = promote_to_production(model_env_name(), sys.argv[1])
    print(f"{model_env_name()} v{promoted.version} -> @{PRODUCTION_ALIAS}")
