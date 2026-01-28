"""
AWS Service integrations: Rekognition, Transcribe, Comprehend
"""
import boto3
from typing import List, Dict, Any, Optional
from botocore.exceptions import ClientError
import time
import json

from config import config
from models.schemas import FrameSignal, TextSignal, TranscriptionSegment
from utils.logger import logger


class AWSServices:
    """Unified AWS service interface"""
    
    def __init__(self):
        self.rekognition = boto3.client(
            'rekognition',
            aws_access_key_id=config.aws.aws_access_key_id,
            aws_secret_access_key=config.aws.aws_secret_access_key,
            region_name=config.aws.aws_region
        )
        self.transcribe = boto3.client(
            'transcribe',
            aws_access_key_id=config.aws.aws_access_key_id,
            aws_secret_access_key=config.aws.aws_secret_access_key,
            region_name=config.aws.aws_region
        )
        self.comprehend = boto3.client(
            'comprehend',
            aws_access_key_id=config.aws.aws_access_key_id,
            aws_secret_access_key=config.aws.aws_secret_access_key,
            region_name=config.aws.aws_region
        )
        self.s3 = boto3.client(
            's3',
            aws_access_key_id=config.aws.aws_access_key_id,
            aws_secret_access_key=config.aws.aws_secret_access_key,
            region_name=config.aws.aws_region
        )
        logger.info("AWS services initialized")
    
    def moderate_image(self, image_path: str, timestamp: float) -> List[FrameSignal]:
        """
        Moderate a single image frame using AWS Rekognition
        
        Args:
            image_path: Path to image file
            timestamp: Video timestamp for this frame
            
        Returns:
            List of detected moderation labels
        """
        try:
            with open(image_path, 'rb') as image_file:
                image_bytes = image_file.read()
            
            response = self.rekognition.detect_moderation_labels(
                Image={'Bytes': image_bytes},
                MinConfidence=config.aws.rekognition_min_confidence
            )
            
            signals = []
            for label in response.get('ModerationLabels', []):
                signal = FrameSignal(
                    time=timestamp,
                    frame_path=image_path,
                    label=label['Name'],
                    score=label['Confidence'] / 100.0,  # Convert to 0-1 range
                    parent_label=label.get('ParentName')
                )
                signals.append(signal)
            
            logger.info(f"Moderated frame at {timestamp}s: {len(signals)} labels detected")
            return signals
            
        except ClientError as e:
            logger.error(f"Rekognition error for {image_path}: {e}")
            return []
        except Exception as e:
            logger.error(f"Error moderating image {image_path}: {e}")
            return []
    
    def moderate_images_batch(self, frames: List[Dict[str, Any]]) -> List[FrameSignal]:
        """
        Moderate multiple frames (calls moderate_image for each)
        
        Args:
            frames: List of dicts with 'path' and 'time' keys
            
        Returns:
            List of all detected signals
        """
        all_signals = []
        for frame in frames:
            signals = self.moderate_image(frame['path'], frame['time'])
            all_signals.extend(signals)
        
        logger.info(f"Batch moderation complete: {len(all_signals)} total signals from {len(frames)} frames")
        return all_signals
    
    def transcribe_audio(self, audio_path: str, job_name: Optional[str] = None) -> List[TranscriptionSegment]:
        """
        Transcribe audio file using AWS Transcribe
        
        Args:
            audio_path: Path to audio file
            job_name: Optional job name (auto-generated if not provided)
            
        Returns:
            List of transcription segments with timestamps
        """
        if job_name is None:
            job_name = f"moderation_{int(time.time())}"
        
        try:
            # Upload audio to S3 (Transcribe requires S3 URI)
            # Note: For production, use proper S3 bucket configuration
            logger.warning("AWS Transcribe requires S3 URI. Using local fallback for audio transcription.")
            # TODO: Implement S3 upload or use local transcription fallback
            return []
            
        except ClientError as e:
            logger.error(f"Transcribe error: {e}")
            return []
        except Exception as e:
            logger.error(f"Error transcribing audio: {e}")
            return []
    
    def moderate_text(self, text: str, timestamp: float = 0.0) -> List[TextSignal]:
        """
        Moderate text using AWS Comprehend
        
        Args:
            text: Text to moderate
            timestamp: Associated timestamp
            
        Returns:
            List of detected text moderation signals
        """
        if not text or len(text.strip()) == 0:
            return []
        
        signals = []
        
        try:
            # Sentiment analysis
            sentiment_response = self.comprehend.detect_sentiment(
                Text=text,
                LanguageCode='en'
            )
            
            sentiment = sentiment_response['Sentiment']
            if sentiment in ['NEGATIVE', 'MIXED']:
                score = sentiment_response['SentimentScore'].get(sentiment.capitalize(), 0.5)
                signals.append(TextSignal(
                    time=timestamp,
                    text=text,
                    label=f"sentiment_{sentiment.lower()}",
                    score=score
                ))
            
            # Toxic content detection (if available in your AWS region)
            try:
                toxic_response = self.comprehend.detect_toxic_content(
                    TextSegments=[{'Text': text}],
                    LanguageCode='en'
                )
                
                for result in toxic_response.get('ResultList', []):
                    for label in result.get('Labels', []):
                        if label['Score'] >= config.aws.comprehend_min_confidence:
                            signals.append(TextSignal(
                                time=timestamp,
                                text=text,
                                label=f"toxic_{label['Name'].lower()}",
                                score=label['Score']
                            ))
            except Exception as e:
                logger.debug(f"Toxic content detection not available: {e}")
            
            logger.info(f"Text moderation complete: {len(signals)} signals detected")
            return signals
            
        except ClientError as e:
            logger.error(f"Comprehend error: {e}")
            return []
        except Exception as e:
            logger.error(f"Error moderating text: {e}")
            return []
    
    def moderate_transcript(self, segments: List[TranscriptionSegment]) -> List[TextSignal]:
        """
        Moderate all segments of a transcript
        
        Args:
            segments: List of transcription segments
            
        Returns:
            List of text moderation signals
        """
        all_signals = []
        for segment in segments:
            signals = self.moderate_text(segment.text, segment.start_time)
            all_signals.extend(signals)
        
        logger.info(f"Transcript moderation complete: {len(all_signals)} signals from {len(segments)} segments")
        return all_signals
