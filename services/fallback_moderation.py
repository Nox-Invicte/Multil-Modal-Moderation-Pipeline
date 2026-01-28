"""
Fallback content moderation without AWS
Uses local models and rule-based detection
"""
import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional
import colorsys

from models.schemas import FrameSignal, TextSignal
from utils.logger import logger


class FallbackModerationService:
    """Local fallback moderation when AWS is unavailable"""
    
    def __init__(self):
        self.violence_keywords = [
            'kill', 'murder', 'death', 'dead', 'blood', 'hurt', 'harm', 'attack',
            'weapon', 'gun', 'knife', 'shoot', 'stab', 'fight', 'assault', 'violence'
        ]
        self.threat_keywords = [
            'threat', 'threaten', 'destroy', 'eliminate', 'terminate', 'annihilate'
        ]
        self.harassment_keywords = [
            'hate', 'idiot', 'stupid', 'loser', 'worthless', 'deserve', 'suffer'
        ]
        logger.info("FallbackModerationService initialized")
    
    def moderate_image(self, image_path: str, timestamp: float = 0.0) -> List[FrameSignal]:
        """
        Fallback image moderation using computer vision heuristics
        Detects: blood/red content, dark/disturbing imagery, skin tone analysis
        """
        try:
            image = cv2.imread(image_path)
            if image is None:
                logger.error(f"Failed to load image: {image_path}")
                return []
            
            signals = []
            
            # 1. Red/Blood detection (high red saturation + darkness)
            blood_score = self._detect_blood_content(image)
            if blood_score > 0.3:
                signals.append(FrameSignal(
                    time=timestamp,
                    frame_path=image_path,
                    label="Blood/Gore",
                    score=min(blood_score, 0.95),
                    parent_label="Violence"
                ))
            
            # 2. Dark/disturbing content detection
            darkness_score = self._detect_dark_content(image)
            if darkness_score > 0.7:
                signals.append(FrameSignal(
                    time=timestamp,
                    frame_path=image_path,
                    label="Visually Disturbing",
                    score=min(darkness_score, 0.90),
                    parent_label="Violence"
                ))
            
            # 3. Skin exposure detection (NSFW)
            skin_score = self._detect_skin_exposure(image)
            if skin_score > 0.6:
                signals.append(FrameSignal(
                    time=timestamp,
                    frame_path=image_path,
                    label="Explicit Content",
                    score=min(skin_score, 0.85),
                    parent_label="Explicit Nudity"
                ))
            
            # 4. Violence indicators (combined red + darkness)
            if blood_score > 0.4 and darkness_score > 0.5:
                violence_score = (blood_score + darkness_score) / 2 * 1.3  # Boost combined signal
                signals.append(FrameSignal(
                    time=timestamp,
                    frame_path=image_path,
                    label="Violence",
                    score=min(violence_score, 0.95),
                    parent_label="Violence"
                ))
            
            if signals:
                logger.info(f"Fallback detection: {len(signals)} signals from {image_path}")
            
            return signals
            
        except Exception as e:
            logger.error(f"Error in fallback image moderation: {e}")
            return []
    
    def _detect_blood_content(self, image: np.ndarray) -> float:
        """
        Detect blood-like content based on red color dominance and saturation
        Returns score 0.0-1.0
        """
        # Convert to HSV for better color analysis
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Define red color ranges in HSV (red wraps around at 0/180)
        lower_red1 = np.array([0, 100, 50])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 100, 50])
        upper_red2 = np.array([180, 255, 255])
        
        # Create masks for red regions
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        red_mask = cv2.bitwise_or(mask1, mask2)
        
        # Calculate percentage of red pixels
        red_percentage = np.sum(red_mask > 0) / (image.shape[0] * image.shape[1])
        
        # Check for dark red (dried blood) - lower value channel
        v_channel = hsv[:, :, 2]
        dark_red_regions = cv2.bitwise_and(red_mask, red_mask, mask=(v_channel < 150).astype(np.uint8) * 255)
        dark_red_percentage = np.sum(dark_red_regions > 0) / (image.shape[0] * image.shape[1])
        
        # Combined score: favor dark red (more blood-like)
        blood_score = (red_percentage * 0.4 + dark_red_percentage * 1.5)
        
        return min(blood_score, 1.0)
    
    def _detect_dark_content(self, image: np.ndarray) -> float:
        """
        Detect dark/disturbing imagery based on brightness and contrast
        Returns score 0.0-1.0
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Calculate average brightness
        avg_brightness = np.mean(gray) / 255.0
        
        # Calculate contrast (standard deviation)
        contrast = np.std(gray) / 128.0
        
        # Dark images with high contrast are often disturbing
        darkness_score = (1.0 - avg_brightness) * 0.7 + contrast * 0.3
        
        # Check for very dark regions (shadows, disturbing scenes)
        very_dark_pixels = np.sum(gray < 50) / (image.shape[0] * image.shape[1])
        
        if very_dark_pixels > 0.4:  # More than 40% very dark
            darkness_score *= 1.3
        
        return min(darkness_score, 1.0)
    
    def _detect_skin_exposure(self, image: np.ndarray) -> float:
        """
        Detect skin-tone exposure (NSFW detection)
        Returns score 0.0-1.0
        """
        # Convert to YCrCb color space (better for skin detection)
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        
        # Skin tone ranges in YCrCb
        lower_skin = np.array([0, 133, 77])
        upper_skin = np.array([255, 173, 127])
        
        skin_mask = cv2.inRange(ycrcb, lower_skin, upper_skin)
        
        # Calculate percentage of skin pixels
        skin_percentage = np.sum(skin_mask > 0) / (image.shape[0] * image.shape[1])
        
        # Large contiguous skin regions are more concerning
        contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            largest_area = cv2.contourArea(largest_contour) / (image.shape[0] * image.shape[1])
            
            # Boost score if large contiguous region
            if largest_area > 0.3:
                skin_percentage *= 1.5
        
        return min(skin_percentage, 1.0)
    
    def moderate_text(self, text: str, timestamp: float = 0.0) -> List[TextSignal]:
        """
        Fallback text moderation using keyword matching
        """
        if not text or len(text.strip()) == 0:
            return []
        
        text_lower = text.lower()
        signals = []
        
        # Check for violence keywords
        violence_matches = sum(1 for kw in self.violence_keywords if kw in text_lower)
        if violence_matches > 0:
            score = min(0.6 + (violence_matches * 0.15), 0.95)
            signals.append(TextSignal(
                time=timestamp,
                text=text,
                label="violence_language",
                score=score
            ))
        
        # Check for threats
        threat_matches = sum(1 for kw in self.threat_keywords if kw in text_lower)
        if threat_matches > 0:
            score = min(0.65 + (threat_matches * 0.15), 0.95)
            signals.append(TextSignal(
                time=timestamp,
                text=text,
                label="threat",
                score=score
            ))
        
        # Check for harassment
        harassment_matches = sum(1 for kw in self.harassment_keywords if kw in text_lower)
        if harassment_matches > 0:
            score = min(0.6 + (harassment_matches * 0.1), 0.90)
            signals.append(TextSignal(
                time=timestamp,
                text=text,
                label="harassment",
                score=score
            ))
        
        return signals
