"""Request and response models for the demo API."""

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ClinicalContext(BaseModel):
    """Optional fields based on clinical-2.csv; models do not consume these values."""

    # Reject misspelled or unexpected fields instead of silently accepting them.
    model_config = ConfigDict(extra="forbid")

    age: int | None = Field(default=None, ge=0, le=130)
    height: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    weight: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    max_weight: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    bmi: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    frequent_pain: str | None = None
    surgery: str | None = None
    risk: str | None = None
    sxkoa: str | None = None
    swelling: str | None = None
    bending_fully: str | None = None
    symptomatic: str | None = None
    crepitus: str | None = None
    koos_pain_score: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)


class ImageResult(BaseModel):
    """Classification and visual outputs for one side."""

    side: str = Field(pattern="^(left|right)$")
    predicted_kl_grade: str
    probabilities: dict[str, float]
    images: dict[str, str]


class InferenceResponse(BaseModel):
    """Response for a bilateral X-ray inference request."""

    left: ImageResult
    right: ImageResult
    clinical_context_provided: bool
    clinical_context_used_by_models: bool = False
    inference_engine: str
    device: str
    model_versions: dict[str, str]
    notes: list[str]

    @field_validator("clinical_context_used_by_models")
    @classmethod
    def reject_clinical_model_input(cls, value):
        """Keep the response honest about clinical fields not reaching models."""
        # This API currently treats clinical data as metadata, never as model input.
        if value is not False:
            raise ValueError("Clinical context is not used by the models.")
        return value
