"""
LLM Client Abstraction for Chase Education Q&A

Supports two backends:
- Together API (default): Uses Together.ai hosted models
- HuggingFace: Loads model locally using transformers

Configuration via environment variables:
- LLM_BACKEND: "together" (default) or "huggingface"
- TOGETHER_API_KEY: Required for Together backend
- HF_MODEL_ID: Model ID for HuggingFace backend (default: ministral/Ministral-3b-instruct)
"""

import os
from abc import ABC, abstractmethod
from dotenv import load_dotenv

load_dotenv()

# Configuration
LLM_BACKEND = os.environ.get("LLM_BACKEND", "together").lower()
HF_MODEL_ID = os.environ.get("HF_MODEL_ID", "ministral/Ministral-3b-instruct")
TOGETHER_MODEL = "mistralai/Ministral-3-14B-Instruct-2512"
LLM_QUIET = os.environ.get("LLM_QUIET", "").lower() in ("1", "true", "yes")

# Available models for comparison
AVAILABLE_MODELS = {
    "ministral-14b": {
        "id": "mistralai/Ministral-3-14B-Instruct-2512",
        "name": "Ministral 14B",
        "provider": "together"
    },
    "llama-70b": {
        "id": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "name": "Llama 3.3 70B",
        "provider": "together"
    },
    "qwen-72b": {
        "id": "Qwen/Qwen2.5-72B-Instruct-Turbo",
        "name": "Qwen 2.5 72B",
        "provider": "together"
    },
    "claude-haiku": {
        "id": "claude-haiku-4-5-20251001",
        "name": "Claude Haiku",
        "provider": "anthropic"
    },
    "claude-sonnet": {
        "id": "claude-sonnet-4-5-20250929",
        "name": "Claude Sonnet",
        "provider": "anthropic"
    }
}


def llm_log(msg: str):
    """Print LLM debug message if not in quiet mode."""
    if not LLM_QUIET:
        print(msg)


class LLMBackend(ABC):
    """Abstract base class for LLM backends."""

    @abstractmethod
    def chat_completion(
        self,
        messages: list,
        max_tokens: int = 500,
        temperature: float = 0
    ) -> str:
        """
        Generate a chat completion.

        Args:
            messages: List of {"role": "system"|"user"|"assistant", "content": str}
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0 = deterministic)

        Returns:
            Generated text response
        """
        pass


class TogetherBackend(LLMBackend):
    """Together.ai API backend."""

    def __init__(self):
        from together import Together

        # Create client with 30 second timeout
        self.client = Together(
            api_key=os.environ.get("TOGETHER_API_KEY"),
            timeout=30.0
        )
        self.model = TOGETHER_MODEL
        llm_log(f"[LLM] Using Together API with model: {self.model}")

    def chat_completion(
        self,
        messages: list,
        max_tokens: int = 500,
        temperature: float = 0
    ) -> str:
        import time

        max_retries = 3

        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # 1s, 2s, 4s
                    llm_log(f"[LLM] API error (attempt {attempt + 1}): {e}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    raise RuntimeError(f"Together API failed after {max_retries} attempts: {e}")


class HuggingFaceBackend(LLMBackend):
    """HuggingFace transformers local backend."""

    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = HF_MODEL_ID
        llm_log(f"[LLM] Loading HuggingFace model: {self.model_id}")

        # Determine device
        # Note: MPS has compatibility issues with some models, so we default to CPU
        # Set HF_DEVICE=mps to force MPS if you know your model is compatible
        forced_device = os.environ.get("HF_DEVICE", "").lower()

        if forced_device:
            self.device = forced_device
            llm_log(f"[LLM] Using forced device: {self.device}")
        elif torch.cuda.is_available():
            self.device = "cuda"
            llm_log(f"[LLM] Using CUDA: {torch.cuda.get_device_name(0)}")
        else:
            # Default to CPU for compatibility (MPS has issues with some models)
            self.device = "cpu"
            llm_log("[LLM] Using CPU (set HF_DEVICE=mps to try Apple Metal)")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model
        dtype = torch.float16 if self.device in ("cuda", "mps") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            device_map="auto" if self.device == "cuda" else None,
            low_cpu_mem_usage=True
        )

        if self.device == "mps":
            self.model = self.model.to(self.device)
        elif self.device == "cpu":
            self.model = self.model.to(self.device)

        self.model.eval()
        llm_log(f"[LLM] Model loaded successfully")

    def chat_completion(
        self,
        messages: list,
        max_tokens: int = 500,
        temperature: float = 0
    ) -> str:
        import torch

        # Apply chat template if available
        if hasattr(self.tokenizer, 'apply_chat_template'):
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        else:
            # Fallback: manual formatting
            prompt = self._format_messages_manually(messages)

        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=4096
        ).to(self.model.device)

        # Generate
        with torch.no_grad():
            if temperature == 0:
                # Greedy decoding
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            else:
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=True,
                    temperature=temperature,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )

        # Decode only the new tokens
        input_length = inputs['input_ids'].shape[1]
        generated_tokens = outputs[0][input_length:]
        response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)

        return response.strip()

    def _format_messages_manually(self, messages: list) -> str:
        """Fallback message formatting if no chat template."""
        formatted = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                formatted += f"<s>[INST] <<SYS>>\n{content}\n<</SYS>>\n\n"
            elif role == "user":
                if formatted:
                    formatted += f"{content} [/INST]"
                else:
                    formatted += f"<s>[INST] {content} [/INST]"
            elif role == "assistant":
                formatted += f" {content}</s><s>[INST] "
        return formatted


# Singleton instance
_client_instance = None


def get_llm_client() -> LLMBackend:
    """Get the configured LLM client (singleton)."""
    global _client_instance

    if _client_instance is None:
        if LLM_BACKEND == "huggingface":
            _client_instance = HuggingFaceBackend()
        else:
            _client_instance = TogetherBackend()

    return _client_instance


def chat_completion(
    messages: list,
    max_tokens: int = 500,
    temperature: float = 0,
    model: str = None
) -> str:
    """
    Convenience function for chat completion.

    Uses the configured backend (Together API or HuggingFace).
    Optionally specify a model key from AVAILABLE_MODELS.
    Set DEFAULT_MODEL env var to override (e.g., "claude-haiku").
    """
    if model and model in AVAILABLE_MODELS:
        return chat_completion_with_model(messages, model, max_tokens, temperature)

    # Check for default model override
    default_model = os.environ.get("DEFAULT_MODEL", "").strip()
    if default_model and default_model in AVAILABLE_MODELS:
        return chat_completion_with_model(messages, default_model, max_tokens, temperature)

    client = get_llm_client()
    return client.chat_completion(messages, max_tokens, temperature)


def chat_completion_with_model(
    messages: list,
    model_key: str,
    max_tokens: int = 500,
    temperature: float = 0
) -> str:
    """
    Chat completion with a specific model.

    Args:
        messages: List of message dicts
        model_key: Key from AVAILABLE_MODELS (e.g., "ministral-14b", "llama-70b")
        max_tokens: Max tokens to generate
        temperature: Sampling temperature

    Returns:
        Generated text response
    """
    import time

    if model_key not in AVAILABLE_MODELS:
        raise ValueError(f"Unknown model: {model_key}. Available: {list(AVAILABLE_MODELS.keys())}")

    model_config = AVAILABLE_MODELS[model_key]
    provider = model_config["provider"]
    model_id = model_config["id"]

    if provider == "anthropic":
        return _anthropic_completion(messages, model_id, max_tokens, temperature)
    elif provider == "together":
        return _together_completion(messages, model_id, max_tokens, temperature)
    else:
        raise ValueError(f"Unknown provider: {provider}")


def _together_completion(
    messages: list,
    model_id: str,
    max_tokens: int,
    temperature: float
) -> str:
    """Direct Together API call with specific model."""
    import time
    from together import Together

    client = Together(
        api_key=os.environ.get("TOGETHER_API_KEY"),
        timeout=60.0
    )

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                llm_log(f"[LLM] API error (attempt {attempt + 1}): {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                raise RuntimeError(f"Together API failed after {max_retries} attempts: {e}")


def _anthropic_completion(
    messages: list,
    model_id: str,
    max_tokens: int,
    temperature: float
) -> str:
    """Direct Anthropic API call with specific model."""
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    # Convert messages format for Anthropic API
    system_msg = None
    api_messages = []
    for msg in messages:
        if msg["role"] == "system":
            system_msg = msg["content"]
        else:
            api_messages.append({"role": msg["role"], "content": msg["content"]})

    response = client.messages.create(
        model=model_id,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system_msg or "",
        messages=api_messages
    )
    return response.content[0].text.strip()


# =============================================================================
# Claude Sonnet for Faithfulness Verification
# =============================================================================

_anthropic_client = None


def get_anthropic_client():
    """Get or create Anthropic client (lazy initialization)."""
    global _anthropic_client
    if _anthropic_client is None:
        try:
            import anthropic
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                llm_log("[LLM] Warning: ANTHROPIC_API_KEY not set, faithfulness check will use Ministral")
                return None
            _anthropic_client = anthropic.Anthropic(api_key=api_key)
            llm_log("[LLM] Using Claude Sonnet for faithfulness verification")
        except ImportError:
            llm_log("[LLM] Warning: anthropic package not installed, faithfulness check will use Ministral")
            return None
    return _anthropic_client


def claude_completion(
    messages: list,
    max_tokens: int = 500,
    temperature: float = 0
) -> str:
    """
    Chat completion using Claude Sonnet.

    Used for faithfulness verification where we want a more capable model.
    Falls back to regular chat_completion if Anthropic not available.
    """
    client = get_anthropic_client()
    if client is None:
        # Fallback to Ministral
        return chat_completion(messages, max_tokens, temperature)

    # Convert messages format for Anthropic API
    system_msg = None
    api_messages = []
    for msg in messages:
        if msg["role"] == "system":
            system_msg = msg["content"]
        else:
            api_messages.append({"role": msg["role"], "content": msg["content"]})

    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=max_tokens,
            system=system_msg or "",
            messages=api_messages
        )
        return response.content[0].text.strip()
    except Exception as e:
        llm_log(f"[LLM] Claude API error: {e}, falling back to Ministral")
        return chat_completion(messages, max_tokens, temperature)
