from .config import DEFAULT_MODEL, EMBED_MODEL, MAX_TOKENS, MODELS_DIR, N_CTX, N_GPU_LAYERS, OS_MODELS, TEMPERATURE


_llm_cache = {}
_embed_model = None


def model_path(model):
    _, filename = OS_MODELS[model]
    return MODELS_DIR / filename


def available_models():
    """Models that are already downloaded, in the same order as OS_MODELS"""
    return [model for model in OS_MODELS if model_path(model).exists()]


def download_models(models=None):
    from huggingface_hub import hf_hub_download

    models = models or list(OS_MODELS)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for model in models:
        repo_id, filename = OS_MODELS[model]
        path = model_path(model)

        if not path.exists():
            print(f"Downloading {model} from {repo_id}...")
            hf_hub_download(repo_id=repo_id, filename=filename, local_dir=MODELS_DIR)
            print(f"{model} Model downloaded to {path}")

        verify_model(model)


def verify_model(model):
    path = model_path(model)
    if path.exists():
        print(f"{model} Model exists! Size: {path.stat().st_size / 1024 ** 2:.2f} MB")
        return True
    print(f"{model} Model could not be found at {path}!")
    return False


def get_embed_model():
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer
        _embed_model = SentenceTransformer(EMBED_MODEL)
    return _embed_model


def get_os_llm(model):
    if model not in _llm_cache:
        from llama_cpp import Llama

        path = model_path(model)
        if not path.exists():
            raise FileNotFoundError(
                f"{model} is not downloaded yet. Run: docintel download --models {model}")

        _llm_cache[model] = Llama(
            model_path=str(path),
            n_gpu_layers=N_GPU_LAYERS,
            n_ctx=N_CTX,
            verbose=False,
        )
    return _llm_cache[model]


def get_llama_response(prompt, model=None, temperature=TEMPERATURE, max_tokens=MAX_TOKENS):
    model = model or DEFAULT_MODEL
    print(f"\nSending prompt to {model}: {prompt.strip()[:100]}...")

    llm = get_os_llm(model)

    # Chat completion wraps the prompt in the model's own template ([INST] for Mistral).
    # With a raw completion the model just carries on writing the prompt instead of answering it.
    response = llm.create_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
    )

    print(f"\nResponding...")
    return response["choices"][0]["message"]["content"] or ""
