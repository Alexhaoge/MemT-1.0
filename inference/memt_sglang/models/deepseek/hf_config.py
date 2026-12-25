"""Register the published DeepSeek schema with native SGLang fields."""

from transformers import (
    AutoConfig,
    AutoTokenizer,
    DeepseekV3Config,
    PreTrainedTokenizerFast,
)

from memt_sglang.models.deepseek.config import native_config_fields, parse_memory_config


class MemTDeepseekV4Config(DeepseekV3Config):
    model_type = "memt_deepseek_v4"
    has_no_defaults_at_init = True

    # SGLang's DeepSeekV4Config defaults that differ from the inherited
    # transformers DeepseekV3Config values.  ``hasattr`` cannot tell these
    # apart because V3 defines them too, so state the V4 values explicitly.
    first_k_dense_replace = 0
    intermediate_size = 2048
    qk_nope_head_dim = 448
    topk_group = 8
    v_head_dim = 512

    # Additional DeepSeekV4Config fields that V3 does not define.  These are
    # copied explicitly instead of importing sglang.srt.configs.deepseek_v4 at
    # module import time: that import pulls in the quantization/triton stack
    # and would make memt_sglang.models.deepseek.hf_config unusable on a host
    # where only the lightweight tokenizer/config path is needed.
    ep_size = 1
    moe_layer_freq = 1
    quantization_config = None
    window_size = 128
    kv_source_layer_ids = ()
    index_source_layer_ids = ()
    candidate_source_layer_id = -1
    candidate_topk_blocks = 0
    candidate_block_size = 0
    engram_layer_ids = ()
    engram_num_embeddings = ()
    engram_max_ngram_size = 1
    engram_vocab_size = 0
    engram_n_heads = 0
    engram_head_dim = 0
    engram_pad_token_id = 2
    engram_compressed_vocab_size = 0
    vision_n_layers = 0
    vision_dim = 1024
    vision_n_heads = 16
    vision_inter_dim = 2816
    vision_patch_size = 14
    vision_rope_theta = 10000.0
    vision_downsample_ratio = 3
    vision_max_n_token = 1024
    vision_min_pixels = 295936
    vision_max_wh_ratio = None
    image_token_id = 129264
    n_hash_layers = 3
    hc_pre_from_prev_sublayer = False
    q_head_norm = True

    def __init__(self, **kwargs):
        source = dict(kwargs, model_type=self.model_type)
        memory_config = parse_memory_config(source)
        fields = native_config_fields(source)
        # DeepseekV3Config.__init__ writes its own V3 defaults for these five
        # fields; set the DeepSeek-V4 values unless the published config
        # explicitly provides them.
        for field_name in (
            "first_k_dense_replace",
            "intermediate_size",
            "qk_nope_head_dim",
            "topk_group",
            "v_head_dim",
        ):
            fields.setdefault(field_name, getattr(type(self), field_name))
        super().__init__(**fields)
        self.memory_config = memory_config

    def to_dict(self):
        result = super().to_dict()
        result.pop("memory_config", None)
        return result


class MemTDeepseekTokenizer(PreTrainedTokenizerFast):
    """Installed data-only tokenizer for native input_ids serving.

    The client chat format handles the checkpoint's native encoder explicitly.
    Register the published tokenizer name so AutoTokenizer need not import the
    checkpoint's modeling_memt.py merely to tokenize or decode server requests.
    """


def register_deepseek_config():
    AutoConfig.register("memt_deepseek_v4", MemTDeepseekV4Config, exist_ok=True)
    AutoTokenizer.register(
        MemTDeepseekV4Config, fast_tokenizer_class=MemTDeepseekTokenizer, exist_ok=True
    )
