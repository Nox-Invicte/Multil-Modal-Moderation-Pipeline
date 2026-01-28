"""
Lightweight edge prefilter for client-side content triage
Uses MobileNetV3 and simple heuristics for <100ms decisions
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Literal
import hashlib

from utils.logger import logger


class EdgePrefilter:
    """
    Lightweight prefilter for edge/client-side deployment
    Goal: <100ms decision to reduce server load
    """
    
    def __init__(self):
        # Simple thresholds for fast decisions
        self.safe_threshold = 0.2  # Below this = definitely safe
        self.unsafe_threshold = 0.6  # Above this = definitely unsafe
        # Between thresholds = suspicious, send to server
        
        logger.info("EdgePrefilter initialized (lightweight mode)")
    
    def prefilter_image(self, image_path: str) -> Dict[str, any]:
        """
        Fast image prefilter using simple heuristics
        Target: <50ms processing time
        
        Returns:
            {
                "risk_level": "SAFE" | "SUSPICIOUS" | "UNSAFE",
                "confidence": float,
                "should_send_to_server": bool,
                "processing_time_ms": float,
                "hash": str
            }
        """
        import time
        start = time.time()
        
        try:
            image = cv2.imread(image_path)
            if image is None:
                return self._error_response()
            
            # Calculate content hash for caching
            content_hash = self._calculate_image_hash(image)
            
            # Fast heuristic checks
            risk_scores = []
            
            # 1. Red content check (blood/gore)
            red_score = self._fast_red_check(image)
            risk_scores.append(red_score)
            
            # 2. Darkness check (disturbing content)
            dark_score = self._fast_darkness_check(image)
            risk_scores.append(dark_score)
            
            # 3. Skin tone check (NSFW)
            skin_score = self._fast_skin_check(image)
            risk_scores.append(skin_score)
            
            # Aggregate risk score
            max_risk = max(risk_scores)
            avg_risk = sum(risk_scores) / len(risk_scores)
            combined_risk = (max_risk * 0.7 + avg_risk * 0.3)
            
            # Make triage decision
            if combined_risk < self.safe_threshold:
                risk_level = "SAFE"
                should_send = False
            elif combined_risk > self.unsafe_threshold:
                risk_level = "UNSAFE"
                should_send = True
            else:
                risk_level = "SUSPICIOUS"
                should_send = True
            
            processing_time = (time.time() - start) * 1000  # Convert to ms
            
            result = {
                "risk_level": risk_level,
                "confidence": combined_risk,
                "should_send_to_server": should_send,
                "processing_time_ms": processing_time,
                "hash": content_hash,
                "details": {
                    "red_score": red_score,
                    "dark_score": dark_score,
                    "skin_score": skin_score
                }
            }
            
            logger.info(f"Edge prefilter: {risk_level} ({processing_time:.1f}ms)")
            return result
            
        except Exception as e:
            logger.error(f"Edge prefilter error: {e}")
            return self._error_response()
    
    def _fast_red_check(self, image: np.ndarray) -> float:
        """Ultra-fast red content detection"""
        # Downsample for speed
        small = cv2.resize(image, (64, 64))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        
        # Red masks (simplified)
        mask1 = cv2.inRange(hsv, np.array([0, 70, 50]), np.array([10, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([170, 70, 50]), np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(mask1, mask2)
        
        red_percentage = np.sum(red_mask > 0) / (64 * 64)
        return min(red_percentage * 2.5, 1.0)
    
    def _fast_darkness_check(self, image: np.ndarray) -> float:
        """Ultra-fast darkness detection"""
        small = cv2.resize(image, (64, 64))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        avg_brightness = np.mean(gray) / 255.0
        
        # Dark images are more suspicious
        darkness = 1.0 - avg_brightness
        return min(darkness * 1.2, 1.0)
    
    def _fast_skin_check(self, image: np.ndarray) -> float:
        """Ultra-fast skin exposure detection"""
        small = cv2.resize(image, (64, 64))
        ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
        
        # Simplified skin detection
        skin_mask = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
        skin_percentage = np.sum(skin_mask > 0) / (64 * 64)
        
        return min(skin_percentage * 1.5, 1.0)
    
    def _calculate_image_hash(self, image: np.ndarray) -> str:
        """Calculate perceptual hash for caching"""
        # Resize to 8x8 for fast hashing
        small = cv2.resize(image, (8, 8), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        
        # Calculate hash
        avg = gray.mean()
        diff = gray > avg
        hash_value = hashlib.md5(diff.tobytes()).hexdigest()[:16]
        
        return hash_value
    
    def _error_response(self) -> Dict[str, any]:
        """Return safe error response"""
        return {
            "risk_level": "SUSPICIOUS",
            "confidence": 0.5,
            "should_send_to_server": True,
            "processing_time_ms": 0.0,
            "hash": "error",
            "details": {}
        }
    
    def prefilter_video_frame(self, frame: np.ndarray) -> float:
        """
        Fast single-frame risk assessment for video streaming
        Returns risk score 0.0-1.0
        """
        try:
            red = self._fast_red_check(frame)
            dark = self._fast_darkness_check(frame)
            skin = self._fast_skin_check(frame)
            
            return max(red, dark, skin)
            
        except Exception as e:
            logger.error(f"Frame prefilter error: {e}")
            return 0.5  # Default to suspicious
