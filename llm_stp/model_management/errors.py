from .results import DependencyCheckResult


class ModelDependencyError(RuntimeError):
    error_code = "dependency_error"

    def __init__(
        self,
        message: str,
        *,
        backend: str | None = None,
        model_name: str | None = None,
        role: str | None = None,
        owner: str | None = None,
        source: str | None = None,
        secret_values: list[str] | None = None,
        suggestions: list[str] | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.backend = backend
        self.model_name = model_name
        self.role = role
        self.owner = owner
        self.source = source
        self.secret_values = secret_values or []
        self.suggestions = suggestions or []

    def redacted_message(self) -> str:
        message = self.message
        for secret in self.secret_values:
            if secret:
                message = message.replace(secret, "[REDACTED]")
        return message

    def to_result(self) -> DependencyCheckResult:
        return DependencyCheckResult(
            status="failed",
            role=self.role,
            owner=self.owner,
            backend=self.backend,
            model_name=self.model_name,
            source=self.source,
            error_code=self.error_code,
            message=self.redacted_message(),
            suggestions=self.suggestions,
        )


class ModelConfigError(ModelDependencyError):
    error_code = "config_error"


class ModelCredentialError(ModelDependencyError):
    error_code = "credential_error"


class ModelNetworkError(ModelDependencyError):
    error_code = "network_error"


class ModelArtifactError(ModelDependencyError):
    error_code = "artifact_error"


class ModelResourceError(ModelDependencyError):
    error_code = "resource_error"


class ModelPrepareError(ModelDependencyError):
    error_code = "prepare_error"
