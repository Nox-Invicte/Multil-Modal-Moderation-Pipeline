"""
Data models and schemas for the moderation system
"""
from typing import List, Optional, Literal
from pydantic import BaseModel, Field
from datetime import datetime


class FrameSignal(BaseModel):
    """Signal from a single video frame"""
    time: float = Field(description="Timestamp in seconds")
    frame_path: str = Field(description="Path to extracted frame")
    label: str = Field(description="Detected category")
    score: float = Field(ge=0, le=1, description="Confidence score")
    parent_label: Optional[str] = Field(None, description="Parent category if hierarchical")


class TextSignal(BaseModel):
    """Signal from transcribed text"""
    time: float = Field(description="Timestamp in seconds")
    text: str = Field(description="Transcribed text")
    label: str = Field(description="Detected category (threat, harassment, etc.)")
    score: float = Field(ge=0, le=1, description="Confidence score")


class AlignedSignal(BaseModel):
    """Aligned multimodal signals at a specific timestamp"""
    time: float
    image_signal: Optional[FrameSignal] = None
    text_signal: Optional[TextSignal] = None


class Evidence(BaseModel):
    """Evidence for a moderation decision"""
    type: Literal["frame", "audio", "text"]
    time: float
    label: Optional[str] = None
    text: Optional[str] = None
    frame_path: Optional[str] = None
    score: Optional[float] = None


class ModerationDecision(BaseModel):
    """Final moderation decision"""
    decision: Literal["ALLOW", "FLAG", "ESCALATE"]
    confidence: float = Field(ge=0, le=1)
    explanation: str
    evidence: List[Evidence] = []
    processing_time: Optional[float] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class VideoMetadata(BaseModel):
    """Metadata about processed video"""
    filename: str
    duration: float
    frame_count: int
    audio_extracted: bool
    format: str


class TranscriptionSegment(BaseModel):
    """Transcription segment with timing"""
    start_time: float
    end_time: float
    text: str
    confidence: Optional[float] = None


class ModerationLabels(BaseModel):
    """AWS Rekognition moderation labels"""
    labels: List[FrameSignal]
    timestamp: float


class ToxicityResult(BaseModel):
    """Text toxicity analysis result"""
    text: str
    labels: List[dict]
    timestamp: float
