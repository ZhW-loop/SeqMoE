import sys
import time
import queue
import threading
import torch
import torch._dynamo
from seqmoe.inference.memory import MemoryManager, load_predictor_checkpoints
from seqmoe.inference.hook import (
    Qwen3RouterHook, GptOssRouterHook,
    add_hook_to_module, remove_hook_from_module
)
from seqmoe.inference.kernel.register_mxfp4_experts import Mxfp4SplitKExperts
from seqmoe.utils.model_config import MODEL_CONFIG
from seqmoe.utils.module_utils import get_target_sub_modules
from typing import Dict, List, Callable, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM, StoppingCriteria
import gc
from transformers import CompileConfig
from seqmoe.inference.harmony import HarmonyChat
from seqmoe.inference.offload_cuda_graph import Qwen3OFFLOADCUDAGRAPH, GptOssOFFLOADCUDAGRAPH
from seqmoe.inference.kernel import (
    register_triton_fused_moe_kernel, register_fa2_static_kv_attention, register_fp8_linear_kernel,
    register_fused_fp8_qkv, register_fused_router_topk,
    register_fused_bf16_qkv, register_mxfp4_experts, register_mxfp4_splitk_moe_kernel,
)

if sys.flags.optimize > 0:
    torch._dynamo.config.rewrite_assert_with_torch_assert = False

class TimeRecorder(StoppingCriteria):
    """Records the time to first token, which approximates the prefill time."""

    def __init__(self):
        self.start = None
        self.ttft = None

    def reset(self, start: float):
        self.start = start
        self.ttft = None

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        if self.ttft is None:
            torch.cuda.synchronize()
            self.ttft = time.perf_counter() - self.start
        return False


class StreamCollector(StoppingCriteria):
    """Forwards the generated tokens to a streamer on a background thread.

    This keeps detokenization off the decode path. The collector does nothing until `start` is
    called.
    """

    _STOP = object()

    def __init__(self):
        self.queue = None
        self.thread = None

    def start(self, streamer, prompt_ids: torch.Tensor):
        """Start streaming a new reply to `streamer`."""
        self.finish()
        # By convention, the first `put` holds the prompt, which `skip_prompt=True` drops.
        streamer.put(prompt_ids.cpu())
        self.queue = queue.SimpleQueue()
        self.thread = threading.Thread(
            target=self._consume, args=(streamer, self.queue), daemon=True
        )
        self.thread.start()

    @classmethod
    def _consume(cls, streamer, q: queue.SimpleQueue):
        try:
            while True:
                token_id = q.get()
                if token_id is cls._STOP:
                    break
                streamer.put(torch.tensor([token_id]))
        finally:
            streamer.end()

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        if self.queue is not None:
            # Under `model.generate` this waits for the token, as the loop does right after.
            self.queue.put(input_ids[0, -1].item())
        return False

    def finish(self):
        """Flush the remaining tokens and wait for the streamer to end. Idempotent."""
        if self.queue is None:
            return
        self.queue.put(self._STOP)
        self.thread.join()
        self.queue = self.thread = None


class PromptTooLongError(ValueError):
    """Raised when the prompt leaves no room in the static KV cache for a generated token."""

    def __init__(self, prompt_len: int, max_len: int):
        super().__init__(f"the prompt ({prompt_len:,} tokens) does not fit in the static KV cache "
                         f"({max_len:,} tokens) with room for the reply")
        self.prompt_len = prompt_len
        self.max_len = max_len


class SeqMoEInfer:
    """Inference engine for MoE models with predictive expert offloading.

    Args:
        model_path: Checkpoint directory. Its name must be a key of `MODEL_CONFIG`.
        num_slots: Capacity of the device expert cache, in experts.
        predictor_file_list: Predictor checkpoints, which together must cover every offloaded layer.
        preds_topk: Number of experts per layer to prefetch at each prediction.
        preds_times: Number of decode steps to forecast for the cache scores.
        start_layer_idx: First offloaded layer. Defaults to the first layer of the model.
        end_layer_idx: End of the offloaded layers, exclusive. Defaults to the number of layers.
        device: Device to run on.
        is_offloading: Whether to offload the experts to host memory. If False, the whole model is
            kept on the device.
        is_prefetch: Whether to prefetch the predicted experts. If False, experts are loaded only
            on a miss, and the predictors still drive the cache eviction.
        predictor_dtype: Precision the predictors run in.
        is_interval_rollout: Whether to refresh the cache scores at intervals
            (`PredictorContainer.ROLLOUT_INTERVAL`) instead of at every decode step.
        max_new_tokens: Default limit on the number of generated tokens per request.
        is_do_sample: Whether to sample by default. If False, decoding is greedy.
        is_e2e_use_cuda_graph: Whether to run the decode step, offloading included, as CUDA graphs.
        is_offloadcg_use_torch_compile: Whether to compile the decode segments before capture.
        max_static_cache_len: Capacity of the static KV cache in tokens, prompt included.
    """

    def __init__(
        self,
        model_path: str,
        num_slots: int,
        
        predictor_file_list: List[str],
        preds_topk: int,
        preds_times: int,
        
        start_layer_idx: int = None,
        end_layer_idx: int = None,
        device: str = "cuda:0",
        is_offloading: bool = True,
        is_prefetch: bool = True,
        predictor_dtype: torch.dtype = torch.bfloat16,
        is_interval_rollout: bool = True,
        
        max_new_tokens: int = 128,
        is_do_sample: bool = True,


        is_e2e_use_cuda_graph: bool = True,
        is_offloadcg_use_torch_compile: bool = True,

        max_static_cache_len: int = 512,
    ):
        self.model_name = model_path.split("/")[-1]
        self.model_config = MODEL_CONFIG[self.model_name]
        
        self.num_slots = num_slots
        
        self.predictor_file_list = predictor_file_list
        self.preds_topk = preds_topk
        self.preds_times = preds_times
        
        self.start_layer_idx = start_layer_idx if start_layer_idx is not None else 0
        self.end_layer_idx = end_layer_idx if end_layer_idx is not None else self.model_config['layer_num']
        self.device = device
        
        self.is_offloading = is_offloading
        self.is_prefetch = is_prefetch
        self.predictor_dtype = predictor_dtype
        self.is_interval_rollout = is_interval_rollout
        
        self.max_new_tokens = max_new_tokens
        self.is_do_sample = is_do_sample


        self.is_e2e_use_cuda_graph = is_e2e_use_cuda_graph
        self.is_offloadcg_use_torch_compile = is_offloadcg_use_torch_compile

        self.max_static_cache_len = max_static_cache_len

        self.time_recorder = TimeRecorder()
        self.stream_collector = StreamCollector()

        # The conversation continued by `chat` and cleared by `new_chat`.
        self.history_messages: List[Dict[str, str]] = []
        # Set when a generation is interrupted, see `single_decode`.
        self._need_hard_reset = False

        # Validate the predictors before loading the model, which is slow.
        if self.is_offloading:
            load_predictor_checkpoints(
                self.predictor_file_list,
                layer_num=self.end_layer_idx - self.start_layer_idx,
                num_experts=self.model_config["num_experts"],
            )

        # Step 1: register the kernels that `from_pretrained` looks up by name.
        register_triton_fused_moe_kernel()
        register_fa2_static_kv_attention()
        register_mxfp4_experts()
        register_mxfp4_splitk_moe_kernel()

        # Step 2: load the model, on the CPU when offloading.
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        # None for models that use a chat template.
        self.harmony = HarmonyChat(self.tokenizer) \
            if self.model_config.get("chat_format") == "harmony" else None
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, 
            dtype=self.model_config["dtype"],
            device_map="cpu" if self.is_offloading else "auto",
            trust_remote_code=False,
            attn_implementation=self.model_config["attn_implementation"],
            experts_implementation=self.model_config["experts_implementation"],
        )
        self.model.eval()

        # Step 3: replace modules of the loaded model with their fused versions.
        register_fused_fp8_qkv(self.model)
        register_fused_bf16_qkv(self.model)
        register_fp8_linear_kernel(self.model, self.device)
        register_fused_router_topk(self.model)
        if not self.is_offloading:
            # With offloading, the memory manager converts the experts layer by layer.
            for module in self.model.modules():
                if isinstance(module, Mxfp4SplitKExperts):
                    module.to_splitk_layout(module.gate_up_proj_blocks.device)

        # Step 4: move the experts to host memory and create the device expert cache.
        if self.is_offloading:
            self.memory_manager = MemoryManager(
                self.model_name, self.model, self.num_slots, 
                self.predictor_file_list, self.preds_topk, self.preds_times,
                device=self.device,
                start_layer_idx=self.start_layer_idx, end_layer_idx=self.end_layer_idx,
                is_prefetch=self.is_prefetch,
                predictor_dtype=self.predictor_dtype,
                is_interval_rollout=self.is_interval_rollout,
            )
        
        # Step 5: move the rest of the model to the device.
        if self.is_offloading:
            self.model.to(self.device)

        # Step 6: attach the offloading hooks to the routers for eager execution.
        if self.is_offloading and not self.is_e2e_use_cuda_graph:
            target_router_module: torch.nn.Module = self.model_config["router_module"]
            router_modules: Dict[str, torch.nn.Module] = get_target_sub_modules(self.model, prefix_name=self.model_name, target_sub_module=target_router_module)
            
            if self.model_name.startswith("Qwen3-"):
                router_hook = Qwen3RouterHook(self.memory_manager)
            elif self.model_name.startswith("GPT-OSS-"):
                router_hook = GptOssRouterHook(self.memory_manager)
            else:
                raise ValueError(f"HOOK Model {self.model_name} is not supported")
            
            idx_parser: Callable = self.model_config['idx_parser']
            for name, router_module in router_modules.items():
                layer_idx, _ = idx_parser(name)
                if layer_idx < self.start_layer_idx or layer_idx >= self.end_layer_idx: continue
                add_hook_to_module(router_module, router_hook)
        
        # Step 7: capture the decode step, offloading included, into CUDA graphs.
        if self.is_offloading and self.is_e2e_use_cuda_graph:
            if self.model_name.startswith("Qwen3-"):
                offload_cuda_graph_cls = Qwen3OFFLOADCUDAGRAPH
            elif self.model_name.startswith("GPT-OSS-"):
                offload_cuda_graph_cls = GptOssOFFLOADCUDAGRAPH
            else:
                raise ValueError(f"HOOK Model {self.model_name} is not supported")
            self.offload_cuda_graph = offload_cuda_graph_cls(
                self.model, self.memory_manager,
                max_static_cache_len=self.max_static_cache_len,
                prefill_experts_implementation=self.model_config["experts_implementation"],
                decode_experts_implementation=self.model_config["experts_implementation"],
                prefill_attention_implementation=self.model_config["attn_implementation"],
                decode_attention_implementation=self.model_config["attn_implementation"],
                use_torch_compile=self.is_offloadcg_use_torch_compile,
            )
    
    def render_prompt(self, messages: List[Dict], tools: Optional[List[Dict]] = None,
                      reasoning_effort: Optional[str] = None) -> List[int]:
        """Convert a conversation to prompt tokens, up to the start of the reply.

        Args:
            messages: The conversation, as OpenAI-style messages.
            tools: Tool definitions offered to the model.
            reasoning_effort: "low", "medium" or "high". Applies to Harmony models only.
        """
        if self.harmony is not None:
            return self.harmony.render(messages, tools=tools, reasoning_effort=reasoning_effort)
        template = self.tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=True,
        )
        return self.tokenizer(template)["input_ids"]

    def single_decode(self, message: List[Dict[str, str]], return_profiling: bool = False, streamer=None,
                      soft_reset: bool = False, tools: Optional[List[Dict]] = None,
                      max_new_tokens: Optional[int] = None, sampling: Optional[Dict] = None,
                      reasoning_effort: Optional[str] = None):
        """Generate the reply to a single conversation.

        Args:
            message: The conversation, as OpenAI-style messages.
            return_profiling: Whether to return the performance metrics too.
            streamer: Optional streamer that receives the tokens as they are generated.
            soft_reset: Whether to keep the experts in the device cache. Ignored after an
                interrupted generation.
            tools: See `render_prompt`.
            max_new_tokens: Overrides the default limit for this call.
            sampling: Overrides any of do_sample, temperature, top_p and top_k for this call.
            reasoning_effort: See `render_prompt`.

        Returns:
            A tuple (input_text, response_text, input_ids, response_ids), followed by a dict of
            metrics if `return_profiling` is set.
        """

        input_ids = torch.tensor([self.render_prompt(message, tools, reasoning_effort)], device=self.device)
        inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
        input_len = inputs["input_ids"].shape[1]

        if hasattr(self, "memory_manager"):
            self.memory_manager.reset(
                batch_size=inputs["input_ids"].shape[0],
                soft=soft_reset and not self._need_hard_reset,
            )
            self._need_hard_reset = False

        if hasattr(self, "offload_cuda_graph"):
            self.offload_cuda_graph.reset(batch_size=inputs["input_ids"].shape[0])

        if streamer is not None:
            self.stream_collector.start(streamer, inputs["input_ids"])

        torch.cuda.synchronize()
        start = time.perf_counter()
        self.time_recorder.reset(start)

        # The time recorder comes first, so the time to first token excludes streaming.
        stopping_criteria = [self.time_recorder]
        if streamer is not None:
            stopping_criteria.append(self.stream_collector)

        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens
        sampling_kwargs = {"do_sample": self.is_do_sample, **(sampling or {})}

        try:
            if self.is_offloading and self.is_e2e_use_cuda_graph:
                with torch.no_grad():
                    outputs = self.offload_cuda_graph.generate(
                        inputs["input_ids"],
                        attention_mask=inputs.get("attention_mask"),
                        max_new_tokens=max_new_tokens,
                        stopping_criteria=stopping_criteria,
                        **sampling_kwargs,
                    )
            else:
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        stopping_criteria=stopping_criteria,
                        **sampling_kwargs,
                        cache_implementation='static',
                        max_cache_len=self.max_static_cache_len,
                        compile_config=CompileConfig(mode='reduce-overhead')
                        if self.is_e2e_use_cuda_graph else None,
                        disable_compile=not self.is_e2e_use_cuda_graph,
                    )
        except BaseException:
            # An interrupted generation leaves the cache in an undefined state.
            self._need_hard_reset = True
            # End the stream so that its consumers do not block.
            self.stream_collector.finish()
            raise

        torch.cuda.synchronize()
        total_time = time.perf_counter() - start
        prefill_time = self.time_recorder.ttft

        # Flushing the stream is not counted in the generation time.
        self.stream_collector.finish()

        sequences = outputs

        input_ids = sequences[0, :input_len]
        response_ids = sequences[0, input_len:]
        input_text = self.tokenizer.decode(input_ids, skip_special_tokens=False)
        response_text = self.tokenizer.decode(response_ids, skip_special_tokens=False)

        if return_profiling:
            num_input = input_ids.shape[0]
            num_response = response_ids.shape[0]
            # The prefill time covers the prompt and the first token, the decode time the rest.
            decode_time = total_time - prefill_time
            # Micro-averaged hit rates of the device cache, and the predictor recall as a dict
            # {K: top-K recall}. They are None without offloading.
            if getattr(self, "memory_manager", None) is not None:
                hit_rates = self.memory_manager.device_cache_ops.hit_rates()
                decode_recall = self.memory_manager.device_cache_ops.decode_recall()
            else:
                hit_rates = {"prefill": None, "decode": None}
                decode_recall = None
            profiling = {
                "num_input": num_input,
                "num_response": num_response,
                "prefill_time": prefill_time,
                "decode_time": decode_time,
                "total_time": total_time,
                "prefill_tps": num_input / prefill_time if prefill_time > 0 else float("nan"),
                "decode_tps": (num_response - 1) / decode_time if num_response > 1 and decode_time > 0 else float("nan"),
                "e2e_tps": num_response / total_time if total_time > 0 else float("nan"),
                "prefill_hit_rate": hit_rates["prefill"],
                "decode_hit_rate": hit_rates["decode"],
                "decode_recall": decode_recall,
            }
            return input_text, response_text, input_ids, response_ids, profiling

        return input_text, response_text, input_ids, response_ids

    def chat(self, messages: List[Dict[str, str]], return_profiling: bool = False, streamer=None):
        """Run one turn of the current conversation.

        The turn is added to the history, without its reasoning, only if the reply is complete. The
        experts in the device cache are kept between turns.

        Args:
            messages: The new messages of this turn.
            return_profiling: See `single_decode`.
            streamer: See `single_decode`.

        Returns:
            The values of `single_decode`, followed by whether the reply was truncated and the turn
            therefore discarded.
        """
        prompt = self.history_messages + list(messages)
        result = self.single_decode(prompt, return_profiling=return_profiling, streamer=streamer,
                                    soft_reset=True)
        response_ids = result[3]

        truncated = not self._ends_with_eos(response_ids)
        if not truncated:
            if self.harmony is not None:
                _, answer, _ = self.harmony.parse(response_ids.tolist())
            else:
                # Drop the special tokens and the reasoning, which ends with `think_end_token`.
                text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
                think_end = self.model_config.get("think_end_token")
                answer = (text.split(think_end)[-1] if think_end else text).strip()
            self.history_messages = prompt + [{"role": "assistant", "content": answer}]
        return (*result, truncated)

    def new_chat(self):
        """Start a new conversation. The device expert cache is left unchanged."""
        self.history_messages = []

    def chat_completion(self, messages: List[Dict], tools: Optional[List[Dict]] = None,
                        max_tokens: Optional[int] = None, sampling: Optional[Dict] = None,
                        return_profiling: bool = False, streamer=None,
                        reasoning_effort: Optional[str] = None):
        """Run one OpenAI-style chat completion.

        Args:
            messages: The full conversation, as OpenAI-style messages.
            tools: See `render_prompt`.
            max_tokens: Limit on the number of generated tokens, further capped by the engine's
                `max_new_tokens` and by the free space in the KV cache.
            sampling: See `single_decode`.
            return_profiling: See `single_decode`.
            streamer: See `single_decode`.
            reasoning_effort: See `render_prompt`.

        Returns:
            The values of `single_decode`, followed by the finish reason, "stop" or "length".

        Raises:
            PromptTooLongError: If the prompt leaves no room for a reply.
        """
        prompt_len = len(self.render_prompt(messages, tools, reasoning_effort))
        limit = self.max_new_tokens if max_tokens is None else min(max_tokens, self.max_new_tokens)
        budget = min(limit, self.max_static_cache_len - prompt_len)
        if budget < 1:
            raise PromptTooLongError(prompt_len, self.max_static_cache_len)

        result = self.single_decode(messages, return_profiling=return_profiling, streamer=streamer,
                                    soft_reset=True, tools=tools, max_new_tokens=budget,
                                    sampling=sampling, reasoning_effort=reasoning_effort)
        finish_reason = "stop" if self._ends_with_eos(result[3]) else "length"
        return (*result, finish_reason)

    def _ends_with_eos(self, response_ids: torch.Tensor) -> bool:
        """Return whether a reply ends with an end-of-sequence token."""
        eos = self.model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or ())
        return response_ids.numel() > 0 and response_ids[-1].item() in eos

    def device_memory(self) -> Dict[str, Optional[int]]:
        """Return the device memory used by the model weights and by the KV cache, in bytes.

        Returns:
            A dict with two entries. `weights` counts the parameters and buffers on the device,
            including the expert slot pool and the resident expert parameters. `kv_cache` is the
            size of the static KV cache, or None if the engine does not own one.
        """
        tensors = [t for t in (*self.model.parameters(), *self.model.buffers()) if t.device.type == "cuda"]
        memory_manager = getattr(self, "memory_manager", None)
        if memory_manager is not None:
            tensors += memory_manager.resident_expert_params.masters
        storages = {}
        for t in tensors:
            s = t.untyped_storage()
            storages[s.data_ptr()] = s.nbytes()

        kv_cache = None
        cache = getattr(getattr(self, "offload_cuda_graph", None), "static_cache", None)
        if cache is not None and all(layer.is_initialized for layer in cache.layers):
            kv_cache = sum(layer.keys.untyped_storage().nbytes() + layer.values.untyped_storage().nbytes()
                           for layer in cache.layers)
        return {"weights": sum(storages.values()), "kv_cache": kv_cache}

    def batched_decode(self, messages: List[List[Dict[str, str]]]): 
        raise NotImplementedError("Batched decode is not supported.")

    def close(self):
        """Release the model and all device memory. The engine cannot be used afterwards."""
        if getattr(self, "stream_collector", None) is not None:
            self.stream_collector.finish()
            self.stream_collector = None
        if getattr(self, "offload_cuda_graph", None) is not None:
            self.offload_cuda_graph.close()
            self.offload_cuda_graph = None
        if getattr(self, "memory_manager", None) is not None:
            self.memory_manager.close()
            self.memory_manager = None
        if getattr(self, "model", None) is not None:
            remove_hook_from_module(self.model, recurse=True)
            self.model = None
        self.tokenizer = self.time_recorder = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(self.device)
