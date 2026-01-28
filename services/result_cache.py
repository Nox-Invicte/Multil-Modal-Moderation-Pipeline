"""
Result caching system for moderation decisions
Reduces latency by avoiding re-processing identical content
"""
import hashlib
import json
import time
from pathlib import Path
from typing import Optional, Dict, Any
import pickle

from utils.logger import logger
from config import config


class ResultCache:
    """Cache moderation results by content hash"""
    
    def __init__(self, cache_dir: str = "./cache", ttl_seconds: int = 3600):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.ttl_seconds = ttl_seconds  # 1 hour default
        logger.info(f"ResultCache initialized (TTL: {ttl_seconds}s)")
    
    def get_file_hash(self, file_path: str) -> str:
        """Calculate SHA-256 hash of file content"""
        sha256 = hashlib.sha256()
        
        with open(file_path, 'rb') as f:
            # Read in chunks for large files
            for chunk in iter(lambda: f.read(8192), b''):
                sha256.update(chunk)
        
        return sha256.hexdigest()[:32]  # Use first 32 chars
    
    def get_cached_result(self, content_hash: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve cached moderation result
        Returns None if not found or expired
        """
        cache_file = self.cache_dir / f"{content_hash}.cache"
        
        if not cache_file.exists():
            return None
        
        try:
            with open(cache_file, 'rb') as f:
                cached_data = pickle.load(f)
            
            # Check expiration
            cached_time = cached_data.get('timestamp', 0)
            if time.time() - cached_time > self.ttl_seconds:
                logger.debug(f"Cache expired for {content_hash}")
                cache_file.unlink()
                return None
            
            logger.info(f"Cache HIT: {content_hash}")
            return cached_data.get('result')
            
        except Exception as e:
            logger.error(f"Cache read error: {e}")
            return None
    
    def save_result(self, content_hash: str, result: Dict[str, Any]):
        """Save moderation result to cache"""
        cache_file = self.cache_dir / f"{content_hash}.cache"
        
        try:
            cached_data = {
                'timestamp': time.time(),
                'result': result,
                'hash': content_hash
            }
            
            with open(cache_file, 'wb') as f:
                pickle.dump(cached_data, f)
            
            logger.debug(f"Cached result: {content_hash}")
            
        except Exception as e:
            logger.error(f"Cache write error: {e}")
    
    def clear_expired(self):
        """Clean up expired cache entries"""
        cleared = 0
        for cache_file in self.cache_dir.glob("*.cache"):
            try:
                with open(cache_file, 'rb') as f:
                    cached_data = pickle.load(f)
                
                cached_time = cached_data.get('timestamp', 0)
                if time.time() - cached_time > self.ttl_seconds:
                    cache_file.unlink()
                    cleared += 1
            except:
                pass
        
        if cleared > 0:
            logger.info(f"Cleared {cleared} expired cache entries")
    
    def clear_all(self):
        """Clear entire cache"""
        count = 0
        for cache_file in self.cache_dir.glob("*.cache"):
            cache_file.unlink()
            count += 1
        logger.info(f"Cleared {count} cache entries")
