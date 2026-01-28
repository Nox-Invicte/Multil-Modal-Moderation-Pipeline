"""
Decision governance and evidence packaging
"""
from typing import List, Dict, Any
from pathlib import Path
import json
from datetime import datetime

from models.schemas import ModerationDecision, Evidence, AlignedSignal
from config import config
from utils.logger import logger


class DecisionEngine:
    """Apply governance rules and package evidence"""
    
    def __init__(self):
        self.escalation_dir = Path(config.escalation_queue_dir)
        self.escalation_dir.mkdir(exist_ok=True)
        logger.info("DecisionEngine initialized")
    
    def make_decision(
        self,
        llm_result: Dict[str, Any],
        aligned_signals: List[AlignedSignal],
        context_summary: Dict[str, Any]
    ) -> ModerationDecision:
        """
        Apply governance rules and make final decision
        
        Args:
            llm_result: Result from LLM reasoning
            aligned_signals: Aligned multimodal signals
            context_summary: Context summary
            
        Returns:
            ModerationDecision with evidence
        """
        llm_decision = llm_result.get("decision", "ALLOW")
        confidence = llm_result.get("confidence", 0.0)
        reasoning = llm_result.get("reasoning", "No explanation provided.")
        
        # Apply deterministic governance rules
        final_decision = self._apply_governance_rules(
            llm_decision,
            confidence,
            aligned_signals,
            context_summary
        )
        
        # Package evidence
        evidence = self._package_evidence(aligned_signals, top_k=3)
        
        # Create decision object
        decision = ModerationDecision(
            decision=final_decision,
            confidence=confidence,
            explanation=reasoning,
            evidence=evidence
        )
        
        # Handle escalation
        if final_decision == "ESCALATE":
            self._save_to_escalation_queue(decision, aligned_signals, context_summary)
        
        logger.info(f"Final decision: {final_decision} (confidence: {confidence:.2f})")
        return decision
    
    def _apply_governance_rules(
        self,
        llm_decision: str,
        confidence: float,
        aligned_signals: List[AlignedSignal],
        context_summary: Dict[str, Any]
    ) -> str:
        """
        Apply hard governance rules on top of LLM decision
        
        Returns:
            Final decision: ALLOW, FLAG, or ESCALATE
        """
        # Rule 1: Low confidence → ESCALATE
        if confidence < config.moderation.escalate_threshold:
            logger.info(f"Escalating due to low confidence: {confidence:.2f}")
            return "ESCALATE"
        
        # Rule 2: Very high confidence violations → FLAG
        if confidence > config.moderation.flag_threshold and llm_decision == "FLAG":
            return "FLAG"
        
        # Rule 3: Multiple multimodal signals → FLAG or ESCALATE
        multimodal_count = context_summary.get('multimodal_signals', 0)
        if multimodal_count >= 3:
            if confidence > 0.7:
                logger.info(f"Flagging due to {multimodal_count} multimodal signals")
                return "FLAG"
            else:
                logger.info(f"Escalating due to {multimodal_count} uncertain multimodal signals")
                return "ESCALATE"
        
        # Rule 4: Explicit violent + threat patterns → FLAG
        categories = set(context_summary.get('detected_categories', []))
        violent_categories = {'Violence', 'Explicit Nudity', 'Weapons', 'Visually Disturbing'}
        threat_categories = {'toxic_threat', 'toxic_harassment', 'sentiment_negative'}
        
        has_violence = bool(violent_categories & categories)
        has_threats = bool(threat_categories & categories)
        
        if has_violence and has_threats and confidence > 0.6:
            logger.info("Flagging due to violence + threat pattern")
            return "FLAG"
        
        # Rule 5: Medium confidence → ESCALATE
        if config.moderation.escalate_threshold <= confidence < config.moderation.flag_threshold:
            if llm_decision == "FLAG":
                return "ESCALATE"
        
        # Default: trust LLM decision
        return llm_decision
    
    def _package_evidence(self, aligned_signals: List[AlignedSignal], top_k: int = 10) -> List[Evidence]:
        """
        Package ALL important evidence items with timestamps
        
        Args:
            aligned_signals: Aligned signals
            top_k: Number of evidence items to include (increased from 3 to 10)
            
        Returns:
            List of Evidence objects with complete timestamps
        """
        evidence_list = []
        
        # Sort by combined score
        def signal_score(s):
            img_score = s.image_signal.score if s.image_signal else 0
            txt_score = s.text_signal.score if s.text_signal else 0
            return max(img_score, txt_score)
        
        sorted_signals = sorted(aligned_signals, key=signal_score, reverse=True)[:top_k]
        
        for signal in sorted_signals:
            # Add frame evidence
            if signal.image_signal:
                evidence_list.append(Evidence(
                    type="frame",
                    time=signal.image_signal.time,
                    label=signal.image_signal.label,
                    frame_path=signal.image_signal.frame_path,
                    score=signal.image_signal.score
                ))
            
            # Add text/audio evidence
            if signal.text_signal:
                evidence_list.append(Evidence(
                    type="audio",
                    time=signal.text_signal.time,
                    label=signal.text_signal.label,
                    text=signal.text_signal.text,
                    score=signal.text_signal.score
                ))
        
        logger.info(f"Packaged {len(evidence_list)} evidence items spanning full content timeline")
        return evidence_list
    
    def _save_to_escalation_queue(
        self,
        decision: ModerationDecision,
        aligned_signals: List[AlignedSignal],
        context_summary: Dict[str, Any]
    ):
        """
        Save escalated case to human review queue
        
        Args:
            decision: Moderation decision
            aligned_signals: All aligned signals
            context_summary: Context summary
        """
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        case_id = f"escalation_{timestamp}"
        
        case_data = {
            "case_id": case_id,
            "timestamp": timestamp,
            "decision": decision.dict(),
            "context_summary": context_summary,
            "all_signals": [
                {
                    "time": s.time,
                    "image": s.image_signal.dict() if s.image_signal else None,
                    "text": s.text_signal.dict() if s.text_signal else None
                }
                for s in aligned_signals
            ]
        }
        
        case_file = self.escalation_dir / f"{case_id}.json"
        with open(case_file, 'w') as f:
            json.dump(case_data, f, indent=2, default=str)
        
        logger.info(f"Saved escalation case: {case_file}")
