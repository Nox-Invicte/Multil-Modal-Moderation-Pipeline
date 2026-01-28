"""
Multimodal signal aggregation and temporal alignment
"""
from typing import List, Dict, Any
from collections import defaultdict

from models.schemas import FrameSignal, TextSignal, AlignedSignal
from utils.logger import logger


class MultimodalAggregator:
    """Aggregate and align signals from different modalities"""
    
    def __init__(self, time_window: float = 2.0):
        """
        Args:
            time_window: Time window (seconds) for aligning signals
        """
        self.time_window = time_window
        logger.info(f"MultimodalAggregator initialized with {time_window}s time window")
    
    def align_signals(
        self,
        image_signals: List[FrameSignal],
        text_signals: List[TextSignal]
    ) -> List[AlignedSignal]:
        """
        Align image and text signals by timestamp
        
        Args:
            image_signals: Signals from image moderation
            text_signals: Signals from text moderation
            
        Returns:
            List of temporally aligned multimodal signals
        """
        aligned = []
        
        # Group signals by time buckets
        time_buckets = defaultdict(lambda: {'image': [], 'text': []})
        
        # Bucket image signals
        for signal in image_signals:
            bucket = int(signal.time / self.time_window)
            time_buckets[bucket]['image'].append(signal)
        
        # Bucket text signals
        for signal in text_signals:
            bucket = int(signal.time / self.time_window)
            time_buckets[bucket]['text'].append(signal)
        
        # Create aligned signals
        for bucket, signals in sorted(time_buckets.items()):
            time = bucket * self.time_window
            
            # Get highest confidence signal from each modality
            image_signal = max(signals['image'], key=lambda s: s.score) if signals['image'] else None
            text_signal = max(signals['text'], key=lambda s: s.score) if signals['text'] else None
            
            if image_signal or text_signal:
                aligned.append(AlignedSignal(
                    time=time,
                    image_signal=image_signal,
                    text_signal=text_signal
                ))
        
        logger.info(f"Aligned {len(aligned)} multimodal signals from {len(image_signals)} image + {len(text_signals)} text signals")
        return aligned
    
    def get_top_signals(self, aligned_signals: List[AlignedSignal], top_k: int = 5) -> List[AlignedSignal]:
        """
        Get top K most concerning signals based on combined scores
        
        Args:
            aligned_signals: List of aligned signals
            top_k: Number of top signals to return
            
        Returns:
            Top K signals sorted by severity
        """
        def signal_severity(signal: AlignedSignal) -> float:
            """Calculate combined severity score"""
            image_score = signal.image_signal.score if signal.image_signal else 0.0
            text_score = signal.text_signal.score if signal.text_signal else 0.0
            
            # If both modalities present, use weighted average with boost
            if signal.image_signal and signal.text_signal:
                return (image_score + text_score) / 2 * 1.2  # 20% boost for multimodal
            else:
                return max(image_score, text_score)
        
        sorted_signals = sorted(aligned_signals, key=signal_severity, reverse=True)
        return sorted_signals[:top_k]
    
    def create_context_summary(self, aligned_signals: List[AlignedSignal]) -> Dict[str, Any]:
        """
        Create a summary of aligned signals for LLM context
        
        Args:
            aligned_signals: List of aligned signals
            
        Returns:
            Dictionary with summarized context
        """
        summary = {
            'total_signals': len(aligned_signals),
            'image_signals': sum(1 for s in aligned_signals if s.image_signal),
            'text_signals': sum(1 for s in aligned_signals if s.text_signal),
            'multimodal_signals': sum(1 for s in aligned_signals if s.image_signal and s.text_signal),
            'max_image_score': 0.0,
            'max_text_score': 0.0,
            'detected_categories': set(),
            'timeline': []
        }
        
        for signal in aligned_signals:
            if signal.image_signal:
                summary['max_image_score'] = max(summary['max_image_score'], signal.image_signal.score)
                summary['detected_categories'].add(signal.image_signal.label)
            
            if signal.text_signal:
                summary['max_text_score'] = max(summary['max_text_score'], signal.text_signal.score)
                summary['detected_categories'].add(signal.text_signal.label)
            
            # Add to timeline
            timeline_entry = {
                'time': signal.time,
                'image': signal.image_signal.label if signal.image_signal else None,
                'text': signal.text_signal.label if signal.text_signal else None
            }
            summary['timeline'].append(timeline_entry)
        
        summary['detected_categories'] = list(summary['detected_categories'])
        
        logger.info(f"Context summary: {summary['total_signals']} signals, {len(summary['detected_categories'])} categories")
        return summary
