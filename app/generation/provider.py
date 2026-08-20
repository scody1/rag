import time
from typing import Tuple, List, Dict
from app.config.settings import settings

class LLMProvider:
    def generate(self, query: str, contexts: List[Dict]) -> Tuple[str, float]:
        raise NotImplementedError

class MockLLMProvider(LLMProvider):
    def generate(self, query: str, contexts: List[Dict]) -> Tuple[str, float]:
        start = time.time()
        time.sleep(0.02)
        answer = "Based on the retrieved context, this is a mocked answer indicating that the information was found."
        if not contexts:
            answer = "The information was not found in the provided documents."
        latency = (time.time() - start) * 1000
        return answer, latency

class GroqLLMProvider(LLMProvider):
    def __init__(self):
        try:
            from groq import Groq
            self.client = Groq(api_key=settings.groq_api_key)
        except Exception as e:
            print(f"Failed to initialize Groq: {e}. Falling back to Mock.")
            self.client = None

    def generate(self, query: str, contexts: List[Dict]) -> Tuple[str, float]:
        if not self.client:
            return MockLLMProvider().generate(query, contexts)
            
        start = time.time()
        
        context_texts = []
        for c in contexts:
            meta = c.get('metadata', {})
            source = meta.get('doc_title', 'Unknown')
            sec = meta.get('section', 'Unknown')
            context_texts.append(f"[{source} - {sec}] {c.get('text', '')}")
            
        context_str = "\n\n".join(context_texts)
        
        prompt = f"""You are a retrieval-grounded assistant.
Answer the user's question using ONLY the supplied context.
If the context does not contain enough information to answer, say "The information was not found in the provided documents."
Do not fabricate facts. Cite source and section metadata when available.

Context:
{context_str}

Question:
{query}"""

        try:
            completion = self.client.chat.completions.create(
                model="llama3-8b-8192",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=150,
            )
            answer = completion.choices[0].message.content
        except Exception as e:
            answer = f"Error during generation: {e}"
            
        latency = (time.time() - start) * 1000
        return answer, latency

def get_llm_provider() -> LLMProvider:
    provider = settings.llm_provider.lower()
    if provider == "groq":
        return GroqLLMProvider()
    return MockLLMProvider()

llm_provider = get_llm_provider()
