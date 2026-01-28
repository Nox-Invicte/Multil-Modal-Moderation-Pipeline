"""
Video decomposition: Extract frames and audio from video files
"""
import cv2
import os
import subprocess
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
import tempfile

from config import config
from models.schemas import VideoMetadata
from utils.logger import logger


class VideoProcessor:
    """Handle video decomposition into frames and audio"""
    
    def __init__(self):
        self.temp_dir = Path(config.temp_dir)
        self.temp_dir.mkdir(exist_ok=True)
        logger.info("VideoProcessor initialized")
    
    def extract_frames(self, video_path: str, output_dir: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Extract frames from video at specified sampling rate
        
        Args:
            video_path: Path to input video file
            output_dir: Directory to save frames (uses temp if not specified)
            
        Returns:
            List of dicts with frame 'path' and 'time' (timestamp in seconds)
        """
        if output_dir is None:
            output_dir = self.temp_dir / "frames"
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)
        
        video_name = Path(video_path).stem
        frames = []
        
        try:
            # Open video file
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                logger.error(f"Failed to open video: {video_path}")
                return []
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0
            
            logger.info(f"Video: {duration:.2f}s, {fps:.2f} FPS, {total_frames} frames")
            
            # Calculate frame interval based on sampling rate
            frame_interval = int(fps / config.video.frame_sampling_rate)
            if frame_interval < 1:
                frame_interval = 1
            
            frame_count = 0
            saved_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Save frame at intervals
                if frame_count % frame_interval == 0:
                    timestamp = frame_count / fps
                    frame_filename = f"{video_name}_frame_{saved_count:04d}.{config.video.output_frame_format}"
                    frame_path = output_path / frame_filename
                    
                    cv2.imwrite(str(frame_path), frame)
                    
                    frames.append({
                        'path': str(frame_path),
                        'time': timestamp,
                        'frame_number': frame_count
                    })
                    saved_count += 1
                
                frame_count += 1
            
            cap.release()
            logger.info(f"Extracted {len(frames)} frames from {video_path}")
            return frames
            
        except Exception as e:
            logger.error(f"Error extracting frames from {video_path}: {e}")
            return []
    
    def extract_audio(self, video_path: str, output_path: Optional[str] = None) -> Optional[str]:
        """
        Extract audio track from video using ffmpeg
        
        Args:
            video_path: Path to input video file
            output_path: Path for output audio file
            
        Returns:
            Path to extracted audio file, or None if extraction failed
        """
        if output_path is None:
            video_name = Path(video_path).stem
            output_path = self.temp_dir / f"{video_name}_audio.{config.video.audio_format}"
        
        output_path = Path(output_path)
        output_path.parent.mkdir(exist_ok=True, parents=True)
        
        try:
            # Use ffmpeg to extract audio
            command = [
                'ffmpeg',
                '-i', video_path,
                '-vn',  # No video
                '-acodec', 'pcm_s16le' if config.video.audio_format == 'wav' else 'libmp3lame',
                '-ar', '16000',  # 16kHz sample rate
                '-ac', '1',  # Mono
                '-y',  # Overwrite output file
                str(output_path)
            ]
            
            result = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            
            if result.returncode == 0 and output_path.exists():
                logger.info(f"Audio extracted to {output_path}")
                return str(output_path)
            else:
                logger.error(f"FFmpeg error: {result.stderr}")
                return None
                
        except FileNotFoundError:
            logger.error("FFmpeg not found. Please install FFmpeg.")
            return None
        except Exception as e:
            logger.error(f"Error extracting audio from {video_path}: {e}")
            return None
    
    def get_video_metadata(self, video_path: str) -> Optional[VideoMetadata]:
        """
        Extract metadata from video file
        
        Args:
            video_path: Path to video file
            
        Returns:
            VideoMetadata object or None if failed
        """
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return None
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0
            
            cap.release()
            
            metadata = VideoMetadata(
                filename=Path(video_path).name,
                duration=duration,
                frame_count=total_frames,
                audio_extracted=False,  # Will be updated after audio extraction
                format=Path(video_path).suffix
            )
            
            return metadata
            
        except Exception as e:
            logger.error(f"Error getting video metadata: {e}")
            return None
    
    def process_video(self, video_path: str) -> Tuple[List[Dict], Optional[str], Optional[VideoMetadata]]:
        """
        Complete video processing: extract frames and audio
        
        Args:
            video_path: Path to input video
            
        Returns:
            Tuple of (frames list, audio_path, metadata)
        """
        logger.info(f"Processing video: {video_path}")
        
        # Get metadata
        metadata = self.get_video_metadata(video_path)
        
        # Extract frames
        frames = self.extract_frames(video_path)
        
        # Extract audio
        audio_path = self.extract_audio(video_path)
        
        if metadata and audio_path:
            metadata.audio_extracted = True
        
        logger.info(f"Video processing complete: {len(frames)} frames, audio={'extracted' if audio_path else 'failed'}")
        return frames, audio_path, metadata
