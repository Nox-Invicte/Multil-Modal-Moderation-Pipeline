"""
Adversarial content detection for resilience against evasion attacks
Detects attempts to bypass moderation through perturbations, steganography, etc.
"""
import cv2
import numpy as np
from typing import Dict, List, Tuple
from pathlib import Path

from utils.logger import logger


class AdversarialDetector:
    """
    Detect adversarial manipulations in images/video frames
    
    Techniques:
    1. Noise analysis - High-frequency perturbations
    2. Consistency checks - Frame-to-frame anomalies
    3. Statistical analysis - Unusual pixel distributions
    4. Edge tampering - Modified boundaries
    """
    
    def __init__(self):
        self.noise_threshold = 0.15  # High noise indicates perturbation
        self.consistency_threshold = 0.25  # Frame similarity threshold
        self.distribution_threshold = 0.20  # Unusual histogram threshold
        
        logger.info("AdversarialDetector initialized")
    
    def detect_adversarial_image(self, image_path: str) -> Dict[str, any]:
        """
        Analyze single image for adversarial manipulation
        
        Returns:
            {
                "is_adversarial": bool,
                "confidence": float,
                "techniques_detected": List[str],
                "details": Dict
            }
        """
        try:
            image = cv2.imread(image_path)
            if image is None:
                return self._safe_response("Image load error")
            
            techniques = []
            scores = []
            details = {}
            
            # 1. High-frequency noise analysis
            noise_score, noise_detail = self._detect_noise_perturbation(image)
            if noise_score > self.noise_threshold:
                techniques.append("noise_perturbation")
                scores.append(noise_score)
                details["noise"] = noise_detail
            
            # 2. Statistical distribution anomalies
            dist_score, dist_detail = self._detect_distribution_anomaly(image)
            if dist_score > self.distribution_threshold:
                techniques.append("distribution_anomaly")
                scores.append(dist_score)
                details["distribution"] = dist_detail
            
            # 3. Edge tampering detection
            edge_score, edge_detail = self._detect_edge_tampering(image)
            if edge_score > self.noise_threshold:
                techniques.append("edge_tampering")
                scores.append(edge_score)
                details["edges"] = edge_detail
            
            # 4. Compression artifacts (steganography indicator)
            comp_score, comp_detail = self._detect_compression_artifacts(image)
            if comp_score > self.noise_threshold:
                techniques.append("compression_artifacts")
                scores.append(comp_score)
                details["compression"] = comp_detail
            
            # Aggregate
            is_adversarial = len(techniques) > 0
            confidence = max(scores) if scores else 0.0
            
            result = {
                "is_adversarial": is_adversarial,
                "confidence": confidence,
                "techniques_detected": techniques,
                "details": details
            }
            
            if is_adversarial:
                logger.warning(f"Adversarial content detected: {techniques} (confidence: {confidence:.2f})")
            
            return result
            
        except Exception as e:
            logger.error(f"Adversarial detection error: {e}")
            return self._safe_response(str(e))
    
    def detect_adversarial_video(self, frames: List[Dict]) -> Dict[str, any]:
        """
        Detect adversarial manipulations across video frames
        
        Args:
            frames: List of frame dicts with 'path' and 'time'
        
        Returns:
            Aggregated adversarial detection result
        """
        try:
            if len(frames) < 2:
                # Single frame, no temporal analysis
                if frames:
                    return self.detect_adversarial_image(frames[0]['path'])
                return self._safe_response("No frames")
            
            per_frame_results = []
            frame_images = []
            
            # Analyze each frame
            for frame in frames[:10]:  # Sample first 10 frames for speed
                result = self.detect_adversarial_image(frame['path'])
                per_frame_results.append(result)
                
                # Load for temporal analysis
                img = cv2.imread(frame['path'])
                if img is not None:
                    frame_images.append(img)
            
            # Temporal consistency check
            temporal_techniques = []
            temporal_scores = []
            
            if len(frame_images) >= 2:
                consistency_score, consistency_detail = self._detect_temporal_inconsistency(frame_images)
                if consistency_score > self.consistency_threshold:
                    temporal_techniques.append("temporal_inconsistency")
                    temporal_scores.append(consistency_score)
            
            # Aggregate all detections
            all_techniques = []
            all_scores = []
            
            for result in per_frame_results:
                if result["is_adversarial"]:
                    all_techniques.extend(result["techniques_detected"])
                    all_scores.append(result["confidence"])
            
            all_techniques.extend(temporal_techniques)
            all_scores.extend(temporal_scores)
            
            # Remove duplicates
            all_techniques = list(set(all_techniques))
            
            is_adversarial = len(all_techniques) > 0
            confidence = max(all_scores) if all_scores else 0.0
            
            return {
                "is_adversarial": is_adversarial,
                "confidence": confidence,
                "techniques_detected": all_techniques,
                "details": {
                    "per_frame_detections": len([r for r in per_frame_results if r["is_adversarial"]]),
                    "total_frames_analyzed": len(per_frame_results)
                }
            }
            
        except Exception as e:
            logger.error(f"Video adversarial detection error: {e}")
            return self._safe_response(str(e))
    
    def _detect_noise_perturbation(self, image: np.ndarray) -> Tuple[float, Dict]:
        """Detect high-frequency noise typical of adversarial perturbations"""
        # Apply high-pass filter
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        high_freq = cv2.absdiff(gray, blurred)
        
        # Measure noise level
        noise_mean = np.mean(high_freq)
        noise_std = np.std(high_freq)
        
        # Normalize to 0-1
        score = min((noise_mean / 255.0) * 3.0, 1.0)
        
        return score, {
            "noise_mean": float(noise_mean),
            "noise_std": float(noise_std)
        }
    
    def _detect_distribution_anomaly(self, image: np.ndarray) -> Tuple[float, Dict]:
        """Detect unusual pixel value distributions"""
        # Calculate histogram
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist = hist.flatten() / hist.sum()  # Normalize
        
        # Detect spikes or gaps (indicators of manipulation)
        hist_std = np.std(hist)
        hist_entropy = -np.sum(hist * np.log2(hist + 1e-10))
        
        # Normal images have entropy ~7-8, manipulated images diverge
        normal_entropy = 7.5
        entropy_deviation = abs(hist_entropy - normal_entropy) / normal_entropy
        
        score = min(entropy_deviation, 1.0)
        
        return score, {
            "entropy": float(hist_entropy),
            "std_dev": float(hist_std)
        }
    
    def _detect_edge_tampering(self, image: np.ndarray) -> Tuple[float, Dict]:
        """Detect modified edges (common in adversarial attacks)"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Canny edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Apply Laplacian for edge sharpness
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        edge_sharpness = np.var(laplacian)
        
        # Abnormally sharp or fuzzy edges indicate tampering
        normal_sharpness = 500.0
        sharpness_deviation = abs(edge_sharpness - normal_sharpness) / normal_sharpness
        
        score = min(sharpness_deviation * 0.5, 1.0)
        
        return score, {
            "edge_sharpness": float(edge_sharpness),
            "edge_pixel_ratio": float(np.sum(edges > 0) / edges.size)
        }
    
    def _detect_compression_artifacts(self, image: np.ndarray) -> Tuple[float, Dict]:
        """Detect unusual compression patterns (steganography indicator)"""
        # DCT-based analysis (JPEG compression artifacts)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Split into 8x8 blocks and analyze
        h, w = gray.shape
        block_size = 8
        artifact_scores = []
        
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = gray[i:i+block_size, j:j+block_size].astype(np.float32)
                
                # DCT transform
                dct = cv2.dct(block)
                
                # Check for unusual high-frequency components
                high_freq_energy = np.sum(np.abs(dct[4:, 4:])) / np.sum(np.abs(dct))
                artifact_scores.append(high_freq_energy)
        
        avg_artifact = np.mean(artifact_scores) if artifact_scores else 0.0
        score = min(avg_artifact * 2.0, 1.0)
        
        return score, {
            "avg_artifact_score": float(avg_artifact)
        }
    
    def _detect_temporal_inconsistency(self, frames: List[np.ndarray]) -> Tuple[float, Dict]:
        """Detect frame-to-frame inconsistencies (deepfakes, splicing)"""
        if len(frames) < 2:
            return 0.0, {}
        
        # Compare consecutive frames
        differences = []
        
        for i in range(len(frames) - 1):
            frame1 = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
            frame2 = cv2.cvtColor(frames[i + 1], cv2.COLOR_BGR2GRAY)
            
            # Resize for speed
            frame1 = cv2.resize(frame1, (64, 64))
            frame2 = cv2.resize(frame2, (64, 64))
            
            # Calculate difference
            diff = cv2.absdiff(frame1, frame2)
            diff_score = np.mean(diff) / 255.0
            differences.append(diff_score)
        
        # High variance indicates splicing/manipulation
        diff_variance = np.var(differences)
        score = min(diff_variance * 10.0, 1.0)
        
        return score, {
            "temporal_variance": float(diff_variance),
            "avg_frame_diff": float(np.mean(differences))
        }
    
    def _safe_response(self, error: str) -> Dict[str, any]:
        """Return safe response on error"""
        return {
            "is_adversarial": False,
            "confidence": 0.0,
            "techniques_detected": [],
            "details": {"error": error}
        }
