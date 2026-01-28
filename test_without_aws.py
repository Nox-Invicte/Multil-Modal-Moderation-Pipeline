"""
Test the system without AWS - uses mock data
"""
from models.schemas import FrameSignal, TextSignal, AlignedSignal
from services.aggregator import MultimodalAggregator
from services.llm_reasoner import LLMReasoner
from services.decision_engine import DecisionEngine

print("=== Testing System Without AWS ===\n")

# Create mock signals
print("1. Creating mock signals...")
image_signals = [
    FrameSignal(time=5.0, frame_path="test_frame.jpg", label="Violence", score=0.88),
    FrameSignal(time=7.0, frame_path="test_frame2.jpg", label="Weapons", score=0.92)
]

text_signals = [
    TextSignal(time=5.0, text="I will hurt you", label="toxic_threat", score=0.91),
    TextSignal(time=7.0, text="You deserve it", label="toxic_harassment", score=0.86)
]

print(f"   Created {len(image_signals)} image signals + {len(text_signals)} text signals")

# Test aggregation
print("\n2. Testing aggregation...")
aggregator = MultimodalAggregator()
aligned_signals = aggregator.align_signals(image_signals, text_signals)
context_summary = aggregator.create_context_summary(aligned_signals)

print(f"   Aligned {len(aligned_signals)} multimodal signals")
print(f"   Detected categories: {', '.join(context_summary['detected_categories'])}")

# Test LLM reasoning (will use fallback if no API key)
print("\n3. Testing LLM reasoning...")
llm_reasoner = LLMReasoner()
llm_result = llm_reasoner.reason(aligned_signals, context_summary)

print(f"   Decision: {llm_result['decision']}")
print(f"   Confidence: {llm_result['confidence']:.2f}")
print(f"   Reasoning: {llm_result['reasoning'][:100]}...")

# Test decision engine
print("\n4. Testing decision engine...")
decision_engine = DecisionEngine()
final_decision = decision_engine.make_decision(llm_result, aligned_signals, context_summary)

print(f"   Final Decision: {final_decision.decision}")
print(f"   Confidence: {final_decision.confidence:.2f}")
print(f"   Evidence items: {len(final_decision.evidence)}")

print("\n=== All Core Components Working! ===")
print("\nNext steps:")
print("1. Add AWS credentials to .env to enable real moderation")
print("2. Install FFmpeg for video processing")
print("3. Run: python main.py")
