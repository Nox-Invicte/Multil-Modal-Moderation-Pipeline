"""
LLM-based reasoning for multimodal content analysis
"""
import httpx
from typing import Dict, Any, List, Optional
import json

from models.schemas import AlignedSignal
from config import config
from utils.logger import logger


class LLMReasoner:
    """Use LLM to reason about multimodal signals"""
    
    def __init__(self):
        self.provider = config.moderation.llm_provider
        self.api_key = config.moderation.llm_api_key
        self.model = config.moderation.llm_model
        
        if not self.api_key:
            logger.warning(f"No API key configured for LLM provider: {self.provider}")
        
        logger.info(f"LLMReasoner initialized with {self.provider}/{self.model}")
    
    def _build_prompt(self, aligned_signals: List[AlignedSignal], context_summary: Dict[str, Any]) -> str:
        """
        Build comprehensive prompt for LLM reasoning with ALL signals
        
        Args:
            aligned_signals: List of aligned multimodal signals
            context_summary: Summary of the context
            
        Returns:
            Formatted prompt string
        """
        prompt = """You are a content moderation expert analyzing media content for safety violations.

You have been provided with multimodal signals from the content:
- Image signals: detected visual content (violence, weapons, explicit content, blood/gore, etc.)
- Text signals: detected harmful language from audio transcription (threats, harassment, hate speech, violence, etc.)

Context Summary:
"""
        prompt += f"- Total signals detected: {context_summary['total_signals']}\n"
        prompt += f"- Image signals: {context_summary['image_signals']}\n"
        prompt += f"- Text signals: {context_summary['text_signals']}\n"
        prompt += f"- Multimodal (both) signals: {context_summary['multimodal_signals']}\n"
        prompt += f"- Categories detected: {', '.join(context_summary['detected_categories'])}\n"
        prompt += f"- Highest image confidence: {context_summary['max_image_score']:.2f}\n"
        prompt += f"- Highest text confidence: {context_summary['max_text_score']:.2f}\n\n"
        
        prompt += "COMPLETE Timeline of ALL Detected Signals:\n"
        prompt += "=" * 60 + "\n"
        
        # Show ALL signals with timestamps
        for i, signal in enumerate(aligned_signals, 1):
            prompt += f"\n{i}. Time: {signal.time:.1f}s\n"
            if signal.image_signal:
                prompt += f"   - IMAGE: {signal.image_signal.label}"
                if signal.image_signal.parent_label:
                    prompt += f" ({signal.image_signal.parent_label})"
                prompt += f" | Confidence: {signal.image_signal.score:.2f}\n"
            if signal.text_signal:
                prompt += f"   - AUDIO/TEXT: \"{signal.text_signal.text}\"\n"
                prompt += f"     → Detected as: {signal.text_signal.label} | Confidence: {signal.text_signal.score:.2f}\n"
        
        prompt += "\n" + "=" * 60 + "\n\n"
        
        prompt += """Based on the COMPLETE timeline above, provide your detailed analysis:

1. Does this content violate safety policies? (YES/NO)
2. Confidence level (0.0 to 1.0)
3. Detailed explanation including:
   - List SPECIFIC timestamps where violations occur
   - What violations were detected at each timestamp
   - How visual and audio signals align or reinforce each other
   - The severity and nature of violations
   - Why this content should be flagged, escalated, or allowed

IMPORTANT: Reference specific timestamps and signal types in your explanation.

Respond in JSON format:
{
  "violates_policy": true/false,
  "confidence": 0.0-1.0,
  "explanation": "your detailed explanation with specific timestamps and violations"
}
"""
        return prompt
    
    def _call_grok(self, prompt: str) -> Optional[Dict[str, Any]]:
        """Call Grok API"""
        try:
            url = "https://api.x.ai/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "You are a content moderation expert. Respond only with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.3
            }
            
            with httpx.Client(timeout=30.0) as client:
                response = client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                
                result = response.json()
                content = result['choices'][0]['message']['content']
                
                # Parse JSON response
                return json.loads(content)
                
        except Exception as e:
            logger.error(f"Grok API error: {e}")
            return None
    
    def _call_openai(self, prompt: str) -> Optional[Dict[str, Any]]:
        """Call OpenAI API"""
        try:
            url = "https://api.openai.com/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "You are a content moderation expert. Respond only with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.3,
                "response_format": {"type": "json_object"}
            }
            
            with httpx.Client(timeout=30.0) as client:
                response = client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                
                result = response.json()
                content = result['choices'][0]['message']['content']
                
                return json.loads(content)
                
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            return None
    
    def reason(
        self,
        aligned_signals: List[AlignedSignal],
        context_summary: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Perform LLM-based reasoning on multimodal signals
        
        Args:
            aligned_signals: List of aligned signals
            context_summary: Context summary from aggregator
            
        Returns:
            Dictionary with decision, confidence, and reasoning
        """
        if not aligned_signals:
            return {
                "decision": "ALLOW",
                "confidence": 1.0,
                "reasoning": "No concerning signals detected in the video."
            }
        
        # Build prompt
        prompt = self._build_prompt(aligned_signals, context_summary)
        
        # Call appropriate LLM
        result = None
        if self.provider == "grok":
            result = self._call_grok(prompt)
        elif self.provider == "openai":
            result = self._call_openai(prompt)
        else:
            logger.error(f"Unsupported LLM provider: {self.provider}")
        
        # Handle LLM failure
        if not result:
            logger.warning("LLM call failed, using fallback reasoning")
            return self._fallback_reasoning(aligned_signals, context_summary)
        
        # Map LLM response to decision format
        decision = "FLAG" if result.get("violates_policy", False) else "ALLOW"
        confidence = float(result.get("confidence", 0.5))
        reasoning = result.get("explanation", "LLM analysis completed.")
        
        logger.info(f"LLM reasoning: {decision} (confidence: {confidence:.2f})")
        
        return {
            "decision": decision,
            "confidence": confidence,
            "reasoning": reasoning
        }
    
    def _fallback_reasoning(
        self,
        aligned_signals: List[AlignedSignal],
        context_summary: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Simple rule-based fallback when LLM is unavailable
        
        Args:
            aligned_signals: List of aligned signals
            context_summary: Context summary
            
        Returns:
            Basic decision based on signal scores
        """
        max_score = max(
            context_summary['max_image_score'],
            context_summary['max_text_score']
        )
        
        multimodal_count = context_summary['multimodal_signals']
        
        # Simple rules
        if max_score > 0.8 or multimodal_count > 2:
            decision = "FLAG"
            reasoning = f"High confidence violations detected (max score: {max_score:.2f}, multimodal signals: {multimodal_count})"
        elif max_score > 0.5:
            decision = "ESCALATE"
            reasoning = f"Uncertain violations detected (max score: {max_score:.2f}). Requires human review."
        else:
            decision = "ALLOW"
            reasoning = "No significant violations detected."
        
        return {
            "decision": decision,
            "confidence": max_score,
            "reasoning": reasoning
        }
