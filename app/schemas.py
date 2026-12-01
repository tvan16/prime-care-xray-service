from typing import List, Optional, Literal
from pydantic import BaseModel, Field, ConfigDict

class Annotation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id: str = Field(min_length=1, max_length=80)
    class_id: int = Field(ge=0, le=8)
    bbox_xyxy: List[float] = Field(min_length=4, max_length=4)
    source: Literal['ai', 'doctor']
    score: Optional[float] = Field(default=None, ge=0, le=1)
    excluded: bool = False

class UpdateImageRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    annotations: List[Annotation] = Field(max_length=1000)
    doctorNote: str = Field(default='', max_length=10000)
    version: int = Field(ge=1)
