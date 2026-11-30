"""Per-model learning rates and VIPER shapes, from the calibration repo's `llmMeta.LLMinfo`.

Learning rates are stored as in `LLMinfo`: the exponent `k` of `10**-k`.
"""

MODEL_IDS = {
    "gpt2": "gpt2",
    "distilgpt2": "distilgpt2",
    "llama3": "meta-llama/Llama-3.1-8B-Instruct",
    "mistral": "mistralai/Ministral-8B-Instruct-2410",
    "qwen7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen05b": "Qwen/Qwen2.5-0.5B-Instruct",
}

# LLMinfo.posthoc: {technique: [lr exponent, ...]}
POSTHOC = {
    "distilgpt2": {"ATS": 3, "TSC": 0},
    "gpt2": {"ATS": 5, "TSC": 1},
    "llama3": {"ATS": 4, "TSC": 0},
    "mistral": {"ATS": 4, "TSC": 1},
    "qwen7b": {"ATS": 4, "TSC": 3},
}

# LLMinfo.vae4llm: {'z' or 'zt': [lr exponent, beta exponent, depth]}; 'zt' trains T jointly.
VIPER = {
    "distilgpt2": {"zt": (4, 2, 3), "z": (4, 3, 3)},
    "gpt2": {"zt": (4, 2, 2), "z": (4, 2, 2)},
    "llama3": {"zt": (4, 3, 3), "z": (4, 2, 2)},
    "mistral": {"zt": (4, 1, 4), "z": (5, 1, 2)},
    "qwen7b": {"zt": (4, 3, 3), "z": (4, 3, 3)},
}

# LLMinfo.initializationScale: std of the normal init of VIPER's linear layers.
INIT_SCALE = {"distilgpt2": 1e-3, "gpt2": 1e-3, "llama3": 1e-4, "mistral": 1e-4, "qwen7b": 1e-4}

# The small Qwen borrows the 7B's settings, so the pipeline can be tried on one GPU or a laptop.
for _table in (POSTHOC, VIPER, INIT_SCALE):
    _table["qwen05b"] = _table["qwen7b"]
