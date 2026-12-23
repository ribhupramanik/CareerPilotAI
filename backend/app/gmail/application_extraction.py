from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class ExtractedApplicationField(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        hide_input_in_errors=True,
    )

    value: str = Field(
        min_length=1,
        max_length=256,
        repr=False,
    )

    source: Literal["subject", "body_text"]

    quote: str = Field(
        min_length=1,
        max_length=1024,
        repr=False,
    )

    @field_validator("value", "quote")
    @classmethod
    def validate_nonblank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Extracted text must not be blank")

        return value

    @model_validator(mode="after")
    def validate_supporting_quote(self) -> Self:
        if self.value not in self.quote:
            raise ValueError("Extracted value must appear in its supporting quote")

        return self


class ApplicationExtraction(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        hide_input_in_errors=True,
    )

    company_name: ExtractedApplicationField | None
    job_title: ExtractedApplicationField | None
    application_reference: ExtractedApplicationField | None
