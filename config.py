"""
Configuration settings for Multimodal Content Moderation System
"""
import os
from typing import Optional
from dataclasses import dataclass
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


@dataclass
class AWSConfig:
    """AWS service configuration"""
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = None
    aws_region: str = "us-east-1"
    
    # Service-specific settings
    rekognition_min_confidence: float = 50.0
    comprehend_min_confidence: float = 0.5
    
    def __post_init__(self):
        # Load from environment if not provided
        if not self.aws_access_key_id:
            self.aws_access_key_id = os.getenv("AWS_ACCESS_KEY_ID")
        if not self.aws_secret_access_key:
            self.aws_secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY")
        if region := os.getenv("AWS_REGION"):
            self.aws_region = region


@dataclass
class VideoConfig:
    """Video processing configuration"""
    frame_sampling_rate: int = 1  # frames per second
    frame_skip_factor: int = 3  # Process every Nth frame (3 = analyze 1 out of 3 frames)
    max_video_duration: int = 300  # seconds (5 minutes)
    supported_formats: tuple = (".mp4", ".mov", ".avi", ".mkv")
    output_frame_format: str = "jpg"
    audio_format: str = "wav"


@dataclass
class ModerationConfig:
    """Moderation decision thresholds"""
    flag_threshold: float = 0.7  # High confidence violations
    escalate_threshold: float = 0.4  # Uncertain cases
    # Below escalate_threshold = ALLOW
    
    # LLM settings
    llm_provider: str = "grok"  # grok, openai, anthropic
    llm_api_key: Optional[str] = None
    llm_model: str = "grok-beta"  # or gpt-4, claude-3-opus
    
    def __post_init__(self):
        if not self.llm_api_key:
            if self.llm_provider == "grok":
                self.llm_api_key = os.getenv("XAI_API_KEY")
            elif self.llm_provider == "openai":
                self.llm_api_key = os.getenv("OPENAI_API_KEY")
            elif self.llm_provider == "anthropic":
                self.llm_api_key = os.getenv("ANTHROPIC_API_KEY")


@dataclass
class AppConfig:
    """Main application configuration"""
    aws: AWSConfig
    video: VideoConfig
    moderation: ModerationConfig
    
    # Service selection
    use_aws: bool = False  # Set to True to use AWS services, False for fallback
    
    # Performance optimization
    use_edge_prefilter: bool = True  # Use lightweight edge prefilter
    enable_caching: bool = True  # Cache moderation results
    cache_ttl_seconds: int = 3600  # Cache time-to-live (1 hour)
    parallel_processing: bool = True  # Process signals in parallel
    
    # Security
    detect_adversarial: bool = True  # Detect adversarial manipulations
    max_upload_size_mb: int = 100  # Max file upload size in MB
    max_video_duration_seconds: int = 300  # Max video duration (5 minutes)
    
    # Paths
    temp_dir: str = "./temp"
    output_dir: str = "./output"
    escalation_queue_dir: str = "./human_queue"
    cache_dir: str = "./cache"
    
    # Logging
    log_level: str = "INFO"
    log_file: str = "moderation.log"
    
    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    max_upload_size_mb: int = 100


def load_config() -> AppConfig:
    """Load configuration from environment and defaults"""
    return AppConfig(
        aws=AWSConfig(),
        video=VideoConfig(),
        moderation=ModerationConfig()
    )


# Global config instance
config = load_config()
