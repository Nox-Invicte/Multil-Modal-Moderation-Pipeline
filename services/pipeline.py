"""
Orchestration pipeline - ties all services together
"""
from typing import Tuple, Dict, Any
from pathlib import Path

from models.schemas import ModerationDecision
from services.video_processor import VideoProcessor
from services.aws_services import AWSServices
from services.aggregator import MultimodalAggregator
from services.llm_reasoner import LLMReasoner
from services.decision_engine import DecisionEngine
from utils.logger import logger


class ModerationPipeline:
    """Complete moderation pipeline orchestration"""
    
    def __init__(self):
        self.video_processor = VideoProcessor()
        self.aws_services = AWSServices()
        self.aggregator = MultimodalAggregator()
        self.llm_reasoner = LLMReasoner()
        self.decision_engine = DecisionEngine()
        logger.info("ModerationPipeline initialized")
    
    def process(self, video_path: str) -> ModerationDecision:
        """
        Run complete moderation pipeline on a video
        
        Args:
            video_path: Path to video file
            
        Returns:
            ModerationDecision
        """
        logger.info(f"Starting pipeline for: {video_path}")
        
        try:
            # Step 1: Video Decomposition
            frames, audio_path, metadata = self.video_processor.process_video(video_path)
            if not frames:
                raise ValueError("No frames extracted from video")
            
            # Step 2: Image Moderation
            image_signals = self.aws_services.moderate_images_batch(frames)
            
            # Step 3: Audio Transcription & Text Moderation
            text_signals = []
            if audio_path:
                # Note: AWS Transcribe requires S3 - implement or use fallback
                logger.warning("Audio transcription skipped (requires S3 setup)")
                # transcription = self.aws_services.transcribe_audio(audio_path)
                # text_signals = self.aws_services.moderate_transcript(transcription)
            
            # Step 4: Aggregation
            aligned_signals = self.aggregator.align_signals(image_signals, text_signals)
            context_summary = self.aggregator.create_context_summary(aligned_signals)
            
            # Step 5: LLM Reasoning
            llm_result = self.llm_reasoner.reason(aligned_signals, context_summary)
            
            # Step 6: Decision & Evidence
            decision = self.decision_engine.make_decision(
                llm_result,
                aligned_signals,
                context_summary
            )
            
            logger.info(f"Pipeline complete: {decision.decision}")
            return decision
            
        except Exception as e:
            logger.error(f"Pipeline error: {e}", exc_info=True)
            
            # Fail safely
            return ModerationDecision(
                decision="ESCALATE",
                confidence=0.0,
                explanation=f"Pipeline error: {str(e)}",
                evidence=[]
            )
