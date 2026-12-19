from dataclasses import dataclass

@dataclass
class CieriConfig:
    # Model Identity
    name: str = "Cieri"
    version: str = "1.0.0"

    # Architecture Dimension (Calculated for ~200M parameters)
    vocab_size: int = 32768
    hidden_size: int = 896
    intermediate_size: int = 2432    # SwiGLU projection dimension
    num_hidden_layers: int = 14
    num_attention_heads: int = 14    # Head dim = 896 / 14 = 64
    num_key_value_heads: int = 2     # Grouped Query Attention (7:1 ratio)
    head_dim: int = 64

    # Context & Positional Encoding
    max_position_embeddings: int = 5120  # 5k context window
    rope_theta: float = 10000.0
    sliding_window: int = 2048           # SWA window for sliding layers

    # Normalization & Activations
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False    # Rich distinct lm_head projections
    dropout: float = 0.0

    # Special Tokens
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 0
    unk_token_id: int = 3

    # ChatML IDs (set by tokenizer)
    im_start_token_id: int = 4
    im_end_token_id: int = 5
