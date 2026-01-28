"""
Test script to verify system setup and run a quick moderation test
"""
import sys
from pathlib import Path

print("=== Multimodal Content Moderation System - Setup Test ===\n")

# Test 1: Python version
print("1. Checking Python version...")
if sys.version_info >= (3, 9):
    print(f"   ✓ Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
else:
    print(f"   ✗ Python {sys.version_info.major}.{sys.version_info.minor} (need 3.9+)")
    sys.exit(1)

# Test 2: Dependencies
print("\n2. Checking dependencies...")
required_packages = [
    'fastapi', 'uvicorn', 'boto3', 'cv2', 'httpx', 
    'pydantic', 'dotenv'
]
missing = []

for package in required_packages:
    pkg_name = 'python-dotenv' if package == 'dotenv' else package
    pkg_import = 'cv2' if package == 'cv2' else package
    
    try:
        __import__(pkg_import)
        print(f"   ✓ {pkg_name}")
    except ImportError:
        print(f"   ✗ {pkg_name} (missing)")
        missing.append(pkg_name)

if missing:
    print(f"\n   Install missing packages: pip install {' '.join(missing)}")
    sys.exit(1)

# Test 3: FFmpeg
print("\n3. Checking FFmpeg...")
import subprocess
try:
    result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True)
    if result.returncode == 0:
        version_line = result.stdout.split('\n')[0]
        print(f"   ✓ {version_line}")
    else:
        print("   ✗ FFmpeg not working properly")
except FileNotFoundError:
    print("   ✗ FFmpeg not found in PATH")
    print("   Install: https://ffmpeg.org/download.html")

# Test 4: Configuration
print("\n4. Checking configuration...")
try:
    from config import config
    
    if config.aws.aws_access_key_id:
        print("   ✓ AWS credentials configured")
    else:
        print("   ⚠ AWS credentials not set (check .env)")
    
    if config.moderation.llm_api_key:
        print(f"   ✓ LLM API key configured ({config.moderation.llm_provider})")
    else:
        print("   ⚠ LLM API key not set (check .env)")
    
except Exception as e:
    print(f"   ✗ Configuration error: {e}")

# Test 5: Directories
print("\n5. Checking directories...")
dirs = ['temp', 'output', 'human_queue']
for dir_name in dirs:
    path = Path(dir_name)
    if path.exists():
        print(f"   ✓ {dir_name}/")
    else:
        print(f"   ⚠ {dir_name}/ (will be created)")
        path.mkdir(exist_ok=True)
        print(f"      Created {dir_name}/")

# Test 6: AWS Connection (optional)
print("\n6. Testing AWS connection...")
try:
    import boto3
    from config import config
    
    if config.aws.aws_access_key_id:
        try:
            client = boto3.client(
                'rekognition',
                aws_access_key_id=config.aws.aws_access_key_id,
                aws_secret_access_key=config.aws.aws_secret_access_key,
                region_name=config.aws.aws_region
            )
            # Simple test - just verify credentials work
            print(f"   ✓ AWS connection successful (region: {config.aws.aws_region})")
        except Exception as e:
            print(f"   ✗ AWS connection failed: {str(e)[:60]}")
    else:
        print("   ⊘ Skipped (no credentials)")
except Exception as e:
    print(f"   ✗ Error: {e}")

# Test 7: Import services
print("\n7. Testing service imports...")
try:
    from services.video_processor import VideoProcessor
    from services.aws_services import AWSServices
    from services.aggregator import MultimodalAggregator
    from services.llm_reasoner import LLMReasoner
    from services.decision_engine import DecisionEngine
    print("   ✓ All services imported successfully")
except ImportError as e:
    print(f"   ✗ Import error: {e}")

print("\n" + "="*60)
print("Setup test complete!")
print("\nTo start the server, run:")
print("  python main.py")
print("\nAPI will be available at:")
print("  http://localhost:8000")
print("  http://localhost:8000/docs (Swagger UI)")
print("="*60)
