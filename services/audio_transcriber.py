"""
Audio transcription fallback using speech_recognition
"""
import speech_recognition as sr
from pathlib import Path
from typing import List, Optional
from pydub import AudioSegment
import tempfile

from models.schemas import TranscriptionSegment
from utils.logger import logger


class AudioTranscriber:
    """Fallback audio transcription without AWS"""
    
    def __init__(self):
        self.recognizer = sr.Recognizer()
        logger.info("AudioTranscriber initialized (using speech_recognition)")
    
    def transcribe_audio(self, audio_path: str) -> List[TranscriptionSegment]:
        """
        Transcribe audio file using speech_recognition library
        Processes audio in chunks to capture complete content
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            List of transcription segments with timestamps
        """
        try:
            audio_file = Path(audio_path)
            
            # Convert to WAV if needed (speech_recognition works best with WAV)
            if audio_file.suffix.lower() != '.wav':
                logger.info(f"Converting {audio_file.suffix} to WAV for transcription")
                wav_path = self._convert_to_wav(audio_path)
            else:
                wav_path = audio_path
            
            # Process audio in chunks for complete coverage
            segments = []
            chunk_duration = 10  # Process 10 seconds at a time
            
            # Get total duration
            audio = AudioSegment.from_wav(wav_path)
            total_duration = len(audio) / 1000.0  # Convert to seconds
            
            logger.info(f"Processing {total_duration:.1f}s audio in {chunk_duration}s chunks")
            
            # Process each chunk
            current_time = 0.0
            while current_time < total_duration:
                try:
                    # Extract chunk
                    start_ms = int(current_time * 1000)
                    end_ms = int(min((current_time + chunk_duration) * 1000, len(audio)))
                    chunk = audio[start_ms:end_ms]
                    
                    # Export chunk to temporary WAV
                    chunk_path = Path(tempfile.gettempdir()) / f"chunk_{int(current_time)}.wav"
                    chunk.export(str(chunk_path), format="wav")
                    
                    # Transcribe chunk
                    with sr.AudioFile(str(chunk_path)) as source:
                        audio_data = self.recognizer.record(source)
                        
                        try:
                            text = self.recognizer.recognize_google(audio_data)
                            
                            if text.strip():  # Only add non-empty transcriptions
                                segment = TranscriptionSegment(
                                    start_time=current_time,
                                    end_time=min(current_time + chunk_duration, total_duration),
                                    text=text,
                                    confidence=0.85
                                )
                                segments.append(segment)
                                logger.info(f"[{current_time:.1f}s-{segment.end_time:.1f}s]: {text[:50]}...")
                        
                        except sr.UnknownValueError:
                            logger.debug(f"No speech detected in chunk at {current_time:.1f}s")
                        except sr.RequestError as e:
                            logger.error(f"Speech recognition error at {current_time:.1f}s: {e}")
                    
                    # Clean up chunk file
                    if chunk_path.exists():
                        chunk_path.unlink()
                    
                    current_time += chunk_duration
                    
                except Exception as e:
                    logger.error(f"Error processing chunk at {current_time:.1f}s: {e}")
                    current_time += chunk_duration
            
            logger.info(f"Transcription complete: {len(segments)} segments from {total_duration:.1f}s audio")
            return segments
            
        except Exception as e:
            logger.error(f"Error transcribing audio: {e}")
            return []
    
    def _convert_to_wav(self, audio_path: str) -> str:
        """Convert audio file to WAV format"""
        try:
            audio = AudioSegment.from_file(audio_path)
            
            # Convert to WAV with standard settings
            wav_path = Path(tempfile.gettempdir()) / f"{Path(audio_path).stem}_converted.wav"
            audio.export(
                str(wav_path),
                format="wav",
                parameters=["-ar", "16000", "-ac", "1"]  # 16kHz, mono
            )
            
            return str(wav_path)
            
        except Exception as e:
            logger.error(f"Error converting audio to WAV: {e}")
            return audio_path
    
    def _get_audio_duration(self, audio_path: str) -> float:
        """Get audio file duration in seconds"""
        try:
            audio = AudioSegment.from_wav(audio_path)
            return len(audio) / 1000.0  # Convert ms to seconds
        except:
            return 0.0
