import time
from typing import Tuple

from app.config.settings import settings

class STTProvider:
    def transcribe(self, audio_bytes: bytes) -> Tuple[str, float]:
        raise NotImplementedError

class MockSTTProvider(STTProvider):
    def transcribe(self, audio_bytes: bytes) -> Tuple[str, float]:
        start = time.time()
        # Simulate network latency based on typical cloud APIs (~20-50ms for extremely fast, 100ms+ for normal)
        time.sleep(0.05)
        text = "What is the capital of Goa and its refund policy?"
        latency = (time.time() - start) * 1000
        return text, latency

class SarvamSTTProvider(STTProvider):
    def transcribe(self, audio_bytes: bytes) -> Tuple[str, float]:
        # Implement real Sarvam STT here
        # For now, unless we have the key, fallback to mock behavior
        if not settings.sarvam_api_key or settings.sarvam_api_key == "your-sarvam-key":
            return MockSTTProvider().transcribe(audio_bytes)
            
        start = time.time()
        # import requests
        # files = {'file': ('audio.webm', audio_bytes, 'audio/webm')}
        # headers = {'api-subscription-key': settings.sarvam_api_key}
        # response = requests.post("https://api.sarvam.ai/speech-to-text", headers=headers, files=files)
        # text = response.json().get('transcript', '')
        text = "Mocked Sarvam Response"
        latency = (time.time() - start) * 1000
        return text, latency

def get_stt_provider() -> STTProvider:
    provider = settings.stt_provider.lower()
    if provider == "sarvam":
        return SarvamSTTProvider()
    return MockSTTProvider()

stt_provider = get_stt_provider()
