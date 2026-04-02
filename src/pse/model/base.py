from __future__ import annotations
import threading, torch
from pse.config import EvolutionConfig
from pse.model.hot_swap import LoraHotSwapper
from pse.model.vllm_server import VLLMServerClient
from pse.utils.logging import get_logger
from pse.utils.prompting import apply_chat_template_if_available, strip_model_markup
log = get_logger("model")

class ModelManager:
    def __init__(self, config: EvolutionConfig):
        self.config = config; self._model = None; self._tokenizer = None
        self._hot_swapper: LoraHotSwapper | None = None; self._inference_lock = threading.Lock()
        self._inference_engine = None; self._sampling_params_cls = None
        self._server_adapter_version: int | None = None

    def load_model(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import get_peft_model, LoraConfig as PeftLoraConfig, TaskType
        cfg = self.config
        log.info("Loading tokenizer: %s", cfg.model.name)
        self._tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, trust_remote_code=True)
        if self._tokenizer.pad_token is None: self._tokenizer.pad_token = self._tokenizer.eos_token
        log.info("Loading HF model for training: %s", cfg.model.name)
        self._model = AutoModelForCausalLM.from_pretrained(cfg.model.name, torch_dtype=getattr(torch, cfg.model.dtype), device_map="auto", trust_remote_code=True)
        peft_cfg = PeftLoraConfig(task_type=TaskType.CAUSAL_LM, r=cfg.lora.rank, lora_alpha=cfg.lora.alpha, lora_dropout=cfg.lora.dropout, target_modules=cfg.lora.target_modules)
        self._model = get_peft_model(self._model, peft_cfg)
        self._model.print_trainable_parameters()
        self._hot_swapper = LoraHotSwapper(
            self._model,
            cfg.model.adapter_dir,
            cfg.model.name,
            lora_name=cfg.model.vllm_server_lora_name,
        )
        self._load_inference_engine()
        self.sync_inference_adapter(force=True)
        log.info("Model loaded with HF training engine + %s inference engine", cfg.model.inference_backend)

    def _load_inference_engine(self):
        backend = self.config.model.inference_backend
        if backend == "hf":
            log.info("Using HF generate as inference backend")
            self._inference_engine = None; self._sampling_params_cls = None
            return
        if backend == "vllm_server":
            cfg = self.config.model
            log.info("Connecting to external vLLM server backend at %s", cfg.vllm_server_url)
            self._inference_engine = VLLMServerClient(
                api_base=cfg.vllm_server_url,
                model_name=cfg.name,
                lora_name=cfg.vllm_server_lora_name,
                api_key=cfg.vllm_server_api_key,
                timeout=cfg.vllm_server_timeout,
                max_workers=cfg.vllm_server_max_workers,
            )
            self._sampling_params_cls = None
            return
        if backend != "vllm":
            raise ValueError(f"Unsupported inference backend: {backend}")

        from vllm import LLM, SamplingParams
        cfg = self.config.model
        log.info("Loading vLLM inference engine: %s", cfg.name)
        self._inference_engine = LLM(
            model=cfg.name,
            tokenizer=cfg.name,
            trust_remote_code=True,
            tensor_parallel_size=cfg.tensor_parallel_size,
            dtype=cfg.dtype,
            max_model_len=cfg.max_seq_len,
            gpu_memory_utilization=cfg.vllm_gpu_memory_utilization,
            enable_lora=True,
            max_lora_rank=self.config.lora.rank,
            max_loras=cfg.vllm_max_loras,
            enforce_eager=cfg.vllm_enforce_eager,
        )
        self._sampling_params_cls = SamplingParams
        log.info("vLLM inference engine ready with LoRA hot-load enabled")

    def _sync_inference_adapter_locked(self, force: bool = False) -> bool:
        if self.config.model.inference_backend != "vllm_server" or self._inference_engine is None or self._hot_swapper is None:
            return False
        version = self._hot_swapper.active_version
        if not force and self._server_adapter_version == version:
            return False
        adapter_path = self._hot_swapper.active_adapter_path
        load_inplace = self._server_adapter_version is not None
        self._inference_engine.load_lora_adapter(
            adapter_path,
            base_model_name=self.config.model.name,
            load_inplace=load_inplace,
        )
        self._server_adapter_version = version
        return True

    def sync_inference_adapter(self, force: bool = False) -> bool:
        with self._inference_lock:
            return self._sync_inference_adapter_locked(force=force)

    def generate(self, prompt: str, max_new_tokens: int = 512, **kw) -> str:
        return self.generate_batch([prompt], max_new_tokens=max_new_tokens, **kw)[0]

    def generate_batch(self, prompts: list[str], max_new_tokens: int = 512, **kw) -> list[str]:
        if not prompts: return []
        formatted_prompts = [
            apply_chat_template_if_available(
                self._tokenizer,
                prompt,
                disable_thinking=self.config.model.disable_thinking,
            )
            for prompt in prompts
        ]
        with self._inference_lock:
            if self.config.model.inference_backend == "vllm_server" and self._inference_engine is not None:
                self._sync_inference_adapter_locked()
                return [
                    strip_model_markup(text)
                    for text in self._inference_engine.generate_batch(formatted_prompts, max_new_tokens=max_new_tokens, **kw)
                ]

            if self._inference_engine is not None:
                sampling_kw = dict(kw)
                sampling_kw.pop("do_sample", None)
                temperature = sampling_kw.pop("temperature", 0.0)
                sampling = self._sampling_params_cls(max_tokens=max_new_tokens, temperature=temperature, **sampling_kw)
                req = self._hot_swapper.build_vllm_request() if self._hot_swapper else None
                outputs = self._inference_engine.generate(formatted_prompts, sampling_params=sampling, use_tqdm=False, lora_request=req)
                return [strip_model_markup(o.outputs[0].text if o.outputs else "") for o in outputs]

            inputs = self._tokenizer(
                formatted_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.config.model.max_seq_len,
            )
            device = next(self._model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            hf_kw = dict(kw)
            temperature = hf_kw.pop("temperature", 0.0)
            do_sample = hf_kw.pop("do_sample", None)
            if do_sample is None:
                do_sample = temperature is not None and temperature > 0
            if do_sample and temperature and temperature > 0:
                hf_kw["temperature"] = temperature
            with torch.no_grad():
                out = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    **hf_kw,
                )
            prompt_lens = inputs["attention_mask"].sum(dim=1).tolist()
            return [
                strip_model_markup(self._tokenizer.decode(out[i][int(prompt_lens[i]):], skip_special_tokens=True))
                for i in range(len(prompts))
            ]

    def get_model(self): return self._model
    def get_tokenizer(self): return self._tokenizer
    @property
    def hot_swapper(self) -> LoraHotSwapper | None: return self._hot_swapper
    @property
    def inference_backend(self) -> str: return self.config.model.inference_backend
    def wait_inference_idle(self, timeout: float = 5.0) -> bool:
        a = self._inference_lock.acquire(timeout=timeout)
        if a: self._inference_lock.release()
        return a
