from __future__ import annotations
import threading, torch
from pse.config import EvolutionConfig
from pse.model.hot_swap import LoraHotSwapper
from pse.utils.logging import get_logger
log = get_logger("model")

class ModelManager:
    def __init__(self, config: EvolutionConfig):
        self.config = config; self._model = None; self._tokenizer = None
        self._hot_swapper: LoraHotSwapper | None = None; self._inference_lock = threading.Lock()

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
        self._hot_swapper = LoraHotSwapper(self._model)
        log.info("Model loaded and LoRA applied")

    def generate(self, prompt: str, max_new_tokens: int = 512, **kw) -> str:
        with self._inference_lock:
            inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.config.model.max_seq_len)
            inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
            with torch.no_grad():
                out = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, **kw)
            return self._tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def get_model(self): return self._model
    def get_tokenizer(self): return self._tokenizer
    @property
    def hot_swapper(self) -> LoraHotSwapper | None: return self._hot_swapper
    def wait_inference_idle(self, timeout: float = 5.0) -> bool:
        a = self._inference_lock.acquire(timeout=timeout)
        if a: self._inference_lock.release()
        return a
