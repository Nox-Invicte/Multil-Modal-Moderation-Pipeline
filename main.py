"""
FastAPI server for multimodal content moderation
"""
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
from pathlib import Path
import time
import shutil
from typing import Optional, List

from config import config
from models.schemas import ModerationDecision, FrameSignal, TextSignal
from services.video_processor import VideoProcessor
from services.fallback_moderation import FallbackModerationService
from services.audio_transcriber import AudioTranscriber
from services.edge_prefilter import EdgePrefilter
from services.result_cache import ResultCache
from services.adversarial_detector import AdversarialDetector
from services.metrics_collector import metrics_collector
from services.aggregator import MultimodalAggregator
from services.llm_reasoner import LLMReasoner
from services.decision_engine import DecisionEngine
from utils.logger import logger
import asyncio
from concurrent.futures import ThreadPoolExecutor
import uuid

# Try to import AWS services, fallback if not available
try:
    from services.aws_services import AWSServices
    AWS_AVAILABLE = True
except ImportError:
    AWS_AVAILABLE = False
    logger.warning("AWS services not available - using fallback only")


# Initialize FastAPI app
app = FastAPI(
    title="Multimodal Content Moderation API",
    description="Analyze images, audio, and videos with edge prefiltering and optimized latency",
    version="2.0.0"
)

# Initialize services
video_processor = VideoProcessor()
audio_transcriber = AudioTranscriber()
edge_prefilter = EdgePrefilter()
result_cache = ResultCache(cache_dir=config.cache_dir, ttl_seconds=config.cache_ttl_seconds)
adversarial_detector = AdversarialDetector()

# Thread pool for parallel processing
executor = ThreadPoolExecutor(max_workers=4)

# Use fallback or AWS based on config
if config.use_aws and AWS_AVAILABLE:
    moderation_service = AWSServices()
    logger.info("Using AWS services for moderation")
else:
    moderation_service = FallbackModerationService()
    logger.info("Using fallback moderation (AWS disabled or unavailable)")

aggregator = MultimodalAggregator()
llm_reasoner = LLMReasoner()
decision_engine = DecisionEngine()

# Create cache directory
Path(config.cache_dir).mkdir(exist_ok=True)

# Create temp directories
Path(config.temp_dir).mkdir(exist_ok=True)
Path(config.output_dir).mkdir(exist_ok=True)


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "service": "Multimodal Content Moderation API",
        "version": "1.0.0"
    }


@app.get("/health")
async def health():
    """Detailed health check"""
    return {
        "status": "healthy",
        "version": "2.0.0",
        "moderation_service": "fallback" if not config.use_aws else "aws",
        "aws_configured": bool(config.aws.aws_access_key_id),
        "llm_configured": bool(config.moderation.llm_api_key),
        "llm_provider": config.moderation.llm_provider,
        "optimizations": {
            "edge_prefilter": config.use_edge_prefilter,
            "caching": config.enable_caching,
            "parallel_processing": config.parallel_processing,
            "frame_skip_factor": config.video.frame_skip_factor,
            "adversarial_detection": config.detect_adversarial
        },
        "limits": {
            "max_upload_mb": config.max_upload_size_mb,
            "max_video_duration_sec": config.max_video_duration_seconds
        },
        "endpoints": {
            "edge_prefilter": "/api/v1/prefilter/image",
            "image": "/api/v1/moderate/image",
            "audio": "/api/v1/moderate/audio", 
            "video": "/api/v1/moderate/video",
            "multimodal": "/api/v1/moderate/multimodal",
            "metrics": "/api/v1/metrics"
        }
    }


@app.get("/api/v1/metrics")
async def get_metrics():
    """
    Get system performance metrics and statistics
    
    Returns:
        Latency stats, decision distribution, cache performance, error rates
    """
    summary = metrics_collector.get_summary()
    return summary


@app.get("/api/v1/metrics/recent")
async def get_recent_requests(limit: int = 100):
    """
    Get recent request logs for debugging
    
    Args:
        limit: Number of recent requests to return (default: 100)
    """
    recent = metrics_collector.get_recent_requests(limit=limit)
    return {"requests": recent, "count": len(recent)}


@app.post("/api/v1/prefilter/image")
async def prefilter_image(image: UploadFile = File(...)):
    """
    Fast edge prefilter for client-side triage (<100ms)
    Returns risk assessment without full moderation
    
    Use this endpoint to quickly determine if content should be sent to full moderation
    """
    start_time = time.time()
    temp_image_path = None
    
    try:
        # Save temporarily
        temp_image_path = Path(config.temp_dir) / f"prefilter_{int(time.time())}_{image.filename}"
        with open(temp_image_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
        
        # Run edge prefilter
        result = edge_prefilter.prefilter_image(str(temp_image_path))
        
        # Cleanup
        if temp_image_path and Path(temp_image_path).exists():
            Path(temp_image_path).unlink()
        
        return {
            "risk_level": result["risk_level"],
            "confidence": result["confidence"],
            "should_send_to_server": result["should_send_to_server"],
            "processing_time_ms": result["processing_time_ms"],
            "recommendation": "Send to full moderation" if result["should_send_to_server"] else "Safe to allow",
            "details": result.get("details", {})
        }
        
    except Exception as e:
        logger.error(f"Prefilter error: {e}")
        if temp_image_path and Path(temp_image_path).exists():
            Path(temp_image_path).unlink()
        
        return {
            "risk_level": "SUSPICIOUS",
            "confidence": 0.5,
            "should_send_to_server": True,
            "processing_time_ms": (time.time() - start_time) * 1000,
            "recommendation": "Error occurred, send to full moderation"
        }


@app.post("/api/v1/moderate/image", response_model=ModerationDecision)
async def moderate_image(image: UploadFile = File(...)):
    """
    Moderate a single image
    
    Args:
        image: Image file (JPG, PNG, etc.)
        
    Returns:
        ModerationDecision with image analysis results
    """
    start_time = time.time()
    temp_image_path = None
    request_id = str(uuid.uuid4())
    request_metrics = metrics_collector.start_request(request_id, "moderate_image")
    
    try:
        # Validate file size
        content = await image.read()
        file_size_mb = len(content) / (1024 * 1024)
        if file_size_mb > config.max_upload_size_mb:
            raise HTTPException(
                status_code=413,
                detail=f"File too large: {file_size_mb:.1f}MB (max: {config.max_upload_size_mb}MB)"
            )
        await image.seek(0)  # Reset file pointer
        
        # Validate file type
        file_ext = Path(image.filename).suffix.lower()
        if file_ext not in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image format. Supported: .jpg, .jpeg, .png, .bmp, .webp"
            )
        
        # Save uploaded image temporarily
        temp_image_path = Path(config.temp_dir) / f"upload_{int(time.time())}_{image.filename}"
        with open(temp_image_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
        
        logger.info(f"Processing image: {image.filename}")
        
        # Calculate content hash for caching
        content_hash = None
        if config.enable_caching:
            content_hash = result_cache.get_file_hash(str(temp_image_path))
            cached_result = result_cache.get_cached_result(content_hash)
            if cached_result:
                logger.info(f"Returning cached result for {image.filename}")
                # Cleanup
                if temp_image_path.exists():
                    temp_image_path.unlink()
                return ModerationDecision(**cached_result)
        
        # Edge prefilter (optional fast triage)
        if config.use_edge_prefilter:
            prefilter_result = edge_prefilter.prefilter_image(str(temp_image_path))
            if prefilter_result["risk_level"] == "SAFE":
                logger.info(f"Edge prefilter: SAFE ({prefilter_result['processing_time_ms']:.1f}ms)")
                decision = ModerationDecision(
                    decision="ALLOW",
                    confidence=1.0 - prefilter_result["confidence"],
                    explanation=f"Edge prefilter determined content is safe (processing: {prefilter_result['processing_time_ms']:.1f}ms)",
                    evidence=[],
                    processing_time=time.time() - start_time
                )
                # Cache and return
                if config.enable_caching:
                    result_cache.save_result(content_hash, decision.dict())
                if temp_image_path.exists():
                    temp_image_path.unlink()
                return decision
        
        # Adversarial detection
        adversarial_result = {"is_adversarial": False, "confidence": 0.0}
        if config.detect_adversarial:
            adversarial_result = adversarial_detector.detect_adversarial_image(str(temp_image_path))
            if adversarial_result["is_adversarial"]:
                logger.warning(f"Adversarial content detected in image: {adversarial_result['techniques_detected']}")
        
        # Image Moderation (Fallback or AWS)
        image_signals = moderation_service.moderate_image(str(temp_image_path), timestamp=0.0)
        
        if not image_signals and not adversarial_result["is_adversarial"]:
            # No violations detected
            decision = ModerationDecision(
                decision="ALLOW",
                confidence=1.0,
                explanation="No policy violations detected in the image.",
                evidence=[],
                processing_time=time.time() - start_time
            )
        elif adversarial_result["is_adversarial"]:
            # Escalate adversarial content
            decision = ModerationDecision(
                decision="ESCALATE",
                confidence=adversarial_result["confidence"],
                explanation=f"Adversarial manipulation detected: {', '.join(adversarial_result['techniques_detected'])}. Content requires human review for verification.",
                evidence=[{"type": "adversarial", "techniques": adversarial_result["techniques_detected"], "confidence": adversarial_result["confidence"]}],
                processing_time=time.time() - start_time
            )
        else:
            # Use LLM for detailed analysis
            from models.schemas import AlignedSignal
            aligned_signals = []
            for sig in image_signals:
                aligned_signals.append(AlignedSignal(
                    time=sig.time,
                    image_signal=sig,
                    text_signal=None
                ))
            
            context_summary = aggregator.create_context_summary(aligned_signals)
            
            # Get LLM reasoning with detailed explanation
            llm_result = llm_reasoner.reason(aligned_signals, context_summary)
            
            # Make final decision
            decision = decision_engine.make_decision(
                llm_result,
                aligned_signals,
                context_summary
            )
            decision.processing_time = time.time() - start_time
        
        logger.info(f"Image moderation complete: {decision.decision} ({decision.processing_time:.2f}s)")
        
        # Cache result
        cache_hit = False
        if config.enable_caching and content_hash:
            result_cache.save_result(content_hash, decision.dict())
        
        # Track metrics
        metrics_collector.end_request(
            request_metrics,
            decision=decision.decision,
            confidence=decision.confidence,
            cache_hit=cache_hit,
            edge_prefilter_used=config.use_edge_prefilter,
            adversarial_detected=adversarial_result["is_adversarial"]
        )
        
        # Cleanup
        if temp_image_path and Path(temp_image_path).exists():
            Path(temp_image_path).unlink()
        
        return decision
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during image moderation: {e}", exc_info=True)
        
        # Track error metrics
        metrics_collector.end_request(
            request_metrics,
            decision="ESCALATE",
            confidence=0.0,
            error=str(e)
        )
        
        if temp_image_path and Path(temp_image_path).exists():
            Path(temp_image_path).unlink()
        
        return ModerationDecision(
            decision="ESCALATE",
            confidence=0.0,
            explanation=f"System error during image moderation: {str(e)}",
            evidence=[],
            processing_time=time.time() - start_time
        )


@app.post("/api/v1/moderate/audio", response_model=ModerationDecision)
async def moderate_audio(audio: UploadFile = File(...)):
    """
    Moderate audio file (transcribe + analyze text)
    
    Args:
        audio: Audio file (MP3, WAV, etc.)
        
    Returns:
        ModerationDecision with audio/text analysis results
    """
    start_time = time.time()
    temp_audio_path = None
    
    try:
        # Validate file type
        file_ext = Path(audio.filename).suffix.lower()
        if file_ext not in ['.mp3', '.wav', '.m4a', '.ogg', '.flac']:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported audio format. Supported: .mp3, .wav, .m4a, .ogg, .flac"
            )
        
        # Save uploaded audio temporarily
        temp_audio_path = Path(config.temp_dir) / f"upload_{int(time.time())}_{audio.filename}"
        with open(temp_audio_path, "wb") as buffer:
            shutil.copyfileobj(audio.file, buffer)
        
        logger.info(f"Processing audio: {audio.filename}")
        
        # Audio Transcription (Fallback speech recognition)
        transcription_segments = audio_transcriber.transcribe_audio(str(temp_audio_path))
        
        # Text Moderation
        text_signals = []
        if transcription_segments:
            for segment in transcription_segments:
                signals = moderation_service.moderate_text(segment.text, segment.start_time)
                text_signals.extend(signals)
            logger.info(f"Transcribed and moderated: {len(text_signals)} text signals")
        else:
            logger.warning("No transcription available for audio file")
        
        if not text_signals:
            decision = ModerationDecision(
                decision="ALLOW",
                confidence=1.0,
                explanation="No harmful content detected in audio transcription.",
                evidence=[],
                processing_time=time.time() - start_time
            )
        else:
            # Use LLM for comprehensive analysis with timestamps
            from models.schemas import AlignedSignal
            aligned_signals = []
            for sig in text_signals:
                aligned_signals.append(AlignedSignal(
                    time=sig.time,
                    image_signal=None,
                    text_signal=sig
                ))
            
            context_summary = aggregator.create_context_summary(aligned_signals)
            
            # Get LLM reasoning
            llm_result = llm_reasoner.reason(aligned_signals, context_summary)
            
            # Make final decision
            decision = decision_engine.make_decision(
                llm_result,
                aligned_signals,
                context_summary
            )
            decision.processing_time = time.time() - start_time
        
        logger.info(f"Audio moderation complete: {decision.decision} ({decision.processing_time:.2f}s)")
        
        # Cleanup
        if temp_audio_path and Path(temp_audio_path).exists():
            Path(temp_audio_path).unlink()
        
        return decision
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during audio moderation: {e}", exc_info=True)
        if temp_audio_path and Path(temp_audio_path).exists():
            Path(temp_audio_path).unlink()
        
        return ModerationDecision(
            decision="ESCALATE",
            confidence=0.0,
            explanation=f"System error during audio moderation: {str(e)}",
            evidence=[],
            processing_time=time.time() - start_time
        )


@app.post("/api/v1/moderate/video", response_model=ModerationDecision)
async def moderate_video(video: UploadFile = File(...)):
    """
    Moderate video content (multimodal: images + audio)
    
    Args:
        video: Video file (MP4, MOV, AVI, MKV)
        
    Returns:
        ModerationDecision with multimodal analysis results
    """
    start_time = time.time()
    temp_video_path = None
    request_id = str(uuid.uuid4())
    request_metrics = metrics_collector.start_request(request_id, "moderate_video")
    
    try:
        # Validate file size
        content = await video.read()
        file_size_mb = len(content) / (1024 * 1024)
        if file_size_mb > config.max_upload_size_mb:
            raise HTTPException(
                status_code=413,
                detail=f"File too large: {file_size_mb:.1f}MB (max: {config.max_upload_size_mb}MB)"
            )
        await video.seek(0)  # Reset file pointer
        
        # Validate file type
        file_ext = Path(video.filename).suffix.lower()
        if file_ext not in config.video.supported_formats:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported video format. Supported: {config.video.supported_formats}"
            )
        
        # Save uploaded video temporarily
        temp_video_path = Path(config.temp_dir) / f"upload_{int(time.time())}_{video.filename}"
        with open(temp_video_path, "wb") as buffer:
            shutil.copyfileobj(video.file, buffer)
        
        logger.info(f"Processing video: {video.filename}")
        
        # Step 1: Video Decomposition
        frames, audio_path, metadata = video_processor.process_video(str(temp_video_path))
        
        # Check video duration
        if metadata.duration > config.max_video_duration_seconds:
            raise HTTPException(
                status_code=413,
                detail=f"Video too long: {metadata.duration:.1f}s (max: {config.max_video_duration_seconds}s)"
            )
        
        if not frames:
            raise HTTPException(
                status_code=400,
                detail="No frames extracted from video"
            )
        
        logger.info(f"Extracted {len(frames)} frames, audio: {bool(audio_path)}")
        
        # Adversarial detection on video frames
        adversarial_result = {"is_adversarial": False, "confidence": 0.0}
        if config.detect_adversarial:
            adversarial_result = adversarial_detector.detect_adversarial_video(frames)
            if adversarial_result["is_adversarial"]:
                logger.warning(f"Adversarial content detected in video: {adversarial_result['techniques_detected']}")
        
        # Step 2: Image Moderation with frame skipping and parallel processing
        image_signals = []
        
        # Apply frame skipping for optimization
        frames_to_process = frames[::config.video.frame_skip_factor]
        logger.info(f"Processing {len(frames_to_process)}/{len(frames)} frames (skip factor: {config.video.frame_skip_factor})")
        
        if config.parallel_processing:
            # Parallel processing of frames
            def process_frame(frame):
                return moderation_service.moderate_image(frame['path'], frame['time'])
            
            # Process frames in parallel
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(process_frame, frames_to_process))
            
            # Flatten results
            for signals in results:
                image_signals.extend(signals)
        else:
            # Sequential processing
            for frame in frames_to_process:
                signals = moderation_service.moderate_image(frame['path'], frame['time'])
                image_signals.extend(signals)
        
        # Step 3: Audio Transcription & Text Moderation
        text_signals = []
        if audio_path:
            logger.info("Transcribing extracted audio...")
            transcription_segments = audio_transcriber.transcribe_audio(audio_path)
            
            if transcription_segments:
                for segment in transcription_segments:
                    signals = moderation_service.moderate_text(segment.text, segment.start_time)
                    text_signals.extend(signals)
                logger.info(f"Processed {len(transcription_segments)} transcription segments")
            else:
                logger.warning("No audio transcription available")
        
        # Step 4: Multimodal Aggregation
        aligned_signals = aggregator.align_signals(image_signals, text_signals)
        context_summary = aggregator.create_context_summary(aligned_signals)
        
        # Step 5: LLM Reasoning
        llm_result = llm_reasoner.reason(aligned_signals, context_summary)
        
        # Step 6: Decision Governance & Evidence Packaging
        final_decision = decision_engine.make_decision(
            llm_result,
            aligned_signals,
            context_summary
        )
        
        # Add processing time
        processing_time = time.time() - start_time
        final_decision.processing_time = processing_time
        
        logger.info(f"Moderation complete: {final_decision.decision} ({processing_time:.2f}s)")
        
        # Track metrics
        metrics_collector.end_request(
            request_metrics,
            decision=final_decision.decision,
            confidence=final_decision.confidence,
            adversarial_detected=adversarial_result["is_adversarial"]
        )
        
        # Cleanup temp files
        cleanup_temp_files(temp_video_path, frames, audio_path)
        
        return final_decision
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during moderation: {e}", exc_info=True)
        
        # Track error metrics
        metrics_collector.end_request(
            request_metrics,
            decision="ESCALATE",
            confidence=0.0,
            error=str(e)
        )
        
        # Cleanup on error
        if temp_video_path:
            cleanup_temp_files(temp_video_path, [], None)
        
        # Fail safely: ESCALATE on errors
        return ModerationDecision(
            decision="ESCALATE",
            confidence=0.0,
            explanation=f"System error during moderation: {str(e)}. Escalated for human review.",
            evidence=[],
            processing_time=time.time() - start_time
        )


@app.post("/api/v1/moderate/multimodal", response_model=ModerationDecision)
async def moderate_multimodal(
    image: Optional[UploadFile] = File(None),
    audio: Optional[UploadFile] = File(None),
    video: Optional[UploadFile] = File(None)
):
    """
    Moderate multiple files together (image + audio + video)
    Combines all signals for comprehensive multimodal analysis
    
    Args:
        image: Optional image file
        audio: Optional audio file
        video: Optional video file
        
    Returns:
        ModerationDecision combining all modalities
    """
    start_time = time.time()
    temp_files = []
    
    try:
        if not any([image, audio, video]):
            raise HTTPException(
                status_code=400,
                detail="At least one file (image, audio, or video) must be provided"
            )
        
        all_image_signals = []
        all_text_signals = []
        
        # Process image if provided
        if image:
            logger.info(f"Processing image component: {image.filename}")
            temp_path = Path(config.temp_dir) / f"multi_img_{int(time.time())}_{image.filename}"
            with open(temp_path, "wb") as buffer:
                shutil.copyfileobj(image.file, buffer)
            temp_files.append(temp_path)
            
            image_signals = moderation_service.moderate_image(str(temp_path), timestamp=0.0)
            all_image_signals.extend(image_signals)
        
        # Process audio if provided
        if audio:
            logger.info(f"Processing audio component: {audio.filename}")
            temp_path = Path(config.temp_dir) / f"multi_aud_{int(time.time())}_{audio.filename}"
            with open(temp_path, "wb") as buffer:
                shutil.copyfileobj(audio.file, buffer)
            temp_files.append(temp_path)
            
            # Transcribe and moderate audio
            transcription_segments = audio_transcriber.transcribe_audio(str(temp_path))
            if transcription_segments:
                for segment in transcription_segments:
                    signals = moderation_service.moderate_text(segment.text, segment.start_time)
                    all_text_signals.extend(signals)
        
        # Process video if provided
        if video:
            logger.info(f"Processing video component: {video.filename}")
            temp_path = Path(config.temp_dir) / f"multi_vid_{int(time.time())}_{video.filename}"
            with open(temp_path, "wb") as buffer:
                shutil.copyfileobj(video.file, buffer)
            temp_files.append(temp_path)
            
            frames, audio_path, metadata = video_processor.process_video(str(temp_path))
            if audio_path:
                temp_files.append(Path(audio_path))
            
            # Process frames with fallback
            for frame in frames:
                signals = moderation_service.moderate_image(frame['path'], frame['time'])
                all_image_signals.extend(signals)
            
            # Add frame paths to cleanup
            for frame in frames:
                temp_files.append(Path(frame['path']))
            
            # Process video audio if available
            if audio_path:
                logger.info("Transcribing video audio...")
                transcription_segments = audio_transcriber.transcribe_audio(audio_path)
                if transcription_segments:
                    for segment in transcription_segments:
                        signals = moderation_service.moderate_text(segment.text, segment.start_time)
                        all_text_signals.extend(signals)
        
        logger.info(f"Multimodal processing: {len(all_image_signals)} image signals, {len(all_text_signals)} text signals")
        
        # Aggregate all signals
        aligned_signals = aggregator.align_signals(all_image_signals, all_text_signals)
        context_summary = aggregator.create_context_summary(aligned_signals)
        
        # LLM Reasoning
        llm_result = llm_reasoner.reason(aligned_signals, context_summary)
        
        # Decision & Evidence
        final_decision = decision_engine.make_decision(
            llm_result,
            aligned_signals,
            context_summary
        )
        
        final_decision.processing_time = time.time() - start_time
        
        logger.info(f"Multimodal moderation complete: {final_decision.decision} ({final_decision.processing_time:.2f}s)")
        
        # Cleanup all temp files
        for temp_file in temp_files:
            if temp_file.exists():
                temp_file.unlink()
        
        return final_decision
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during multimodal moderation: {e}", exc_info=True)
        
        # Cleanup on error
        for temp_file in temp_files:
            if temp_file.exists():
                temp_file.unlink()
        
        return ModerationDecision(
            decision="ESCALATE",
            confidence=0.0,
            explanation=f"System error during multimodal moderation: {str(e)}",
            evidence=[],
            processing_time=time.time() - start_time
        )


def cleanup_temp_files(video_path: Optional[Path], frames: list, audio_path: Optional[str]):
    """Clean up temporary files"""
    try:
        # Remove video file
        if video_path and Path(video_path).exists():
            Path(video_path).unlink()
        
        # Remove frame files
        for frame in frames:
            frame_path = Path(frame['path'])
            if frame_path.exists():
                frame_path.unlink()
        
        # Remove audio file
        if audio_path and Path(audio_path).exists():
            Path(audio_path).unlink()
        
        logger.debug("Temp files cleaned up")
    except Exception as e:
        logger.warning(f"Error cleaning up temp files: {e}")


if __name__ == "__main__":
    import uvicorn
    
    logger.info(f"Starting server on {config.api_host}:{config.api_port}")
    uvicorn.run(
        app,
        host=config.api_host,
        port=config.api_port,
        log_level=config.log_level.lower()
    )
