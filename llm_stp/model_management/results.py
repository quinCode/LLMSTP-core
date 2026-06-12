from dataclasses import dataclass, field


@dataclass(frozen=True)
class DependencyCheckResult:
    status: str
    role: str | None = None
    owner: str | None = None
    backend: str | None = None
    model_name: str | None = None
    source: str | None = None
    error_code: str | None = None
    message: str | None = None
    suggestions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        payload = {
            "status": self.status,
            "role": self.role,
            "owner": self.owner,
            "backend": self.backend,
            "model_name": self.model_name,
            "source": self.source,
            "error_code": self.error_code,
            "message": self.message,
            "suggestions": self.suggestions,
        }
        return {key: value for key, value in payload.items() if value not in (None, [])}
