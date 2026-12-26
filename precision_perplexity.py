import math
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from quantization import append_quantized, dequantize_int8, quantize_int8, tensor_bytes

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
DEVICE = "cuda"
NUM_NEW_TOKENS = 30

PROMPT = "The history of artificial intelligence began with early philosophical debates about"


def quantize_dequantize_int8(x: torch.Tensor) -> torch.Tensor:
    return dequantize_int8(*quantize_int8(x), x.dtype)


def generate_fp16_reference(model, input_ids, num_new_tokens):
    """Normal greedy decode, full FP16 cache. Records the log-prob of each chosen token."""
    if num_new_tokens < 0:
        raise ValueError(f"num_new_tokens must be non-negative, got {num_new_tokens}")
    generated = input_ids.clone()
    logprobs = []
    if num_new_tokens == 0:
        return generated, logprobs
    with torch.inference_mode():
        outputs = model(generated, use_cache=True)
        past = outputs.past_key_values
        for _ in range(num_new_tokens):
            logits = outputs.logits[:, -1, :]
            log_probs = F.log_softmax(logits.float(), dim=-1)
            next_id = logits.argmax(dim=-1, keepdim=True)
            logprobs.append(log_probs[0, next_id.item()].item())
            generated = torch.cat([generated, next_id], dim=1)
            outputs = model(next_id, past_key_values=past, use_cache=True)
            past = outputs.past_key_values
    return generated, logprobs


def evaluate_under_int8_cache(model, full_sequence, prompt_len):
    """Replay the SAME token sequence, teacher-forced, but quantize+dequantize
    every layer's stored K,V after every single step -- simulating a real INT8 cache."""
    logprobs = []
    disagreements = 0
    prompt_ids = full_sequence[:, :prompt_len]

    with torch.inference_mode():
        outputs = model(prompt_ids, use_cache=True)
        past = outputs.past_key_values
        for layer in past.layers:
            layer.keys = quantize_dequantize_int8(layer.keys)
            layer.values = quantize_dequantize_int8(layer.values)

        for step in range(full_sequence.shape[1] - prompt_len):
            logits = outputs.logits[:, -1, :]
            log_probs = F.log_softmax(logits.float(), dim=-1)

            actual_next_id = full_sequence[:, prompt_len + step: prompt_len + step + 1]
            argmax_id = logits.argmax(dim=-1, keepdim=True)
            if argmax_id.item() != actual_next_id.item():
                disagreements += 1
            logprobs.append(log_probs[0, actual_next_id.item()].item())

            outputs = model(actual_next_id, past_key_values=past, use_cache=True)
            past = outputs.past_key_values
            for layer in past.layers:
                layer.keys = quantize_dequantize_int8(layer.keys)
                layer.values = quantize_dequantize_int8(layer.values)

    return logprobs, disagreements


def load_dequantized(layer, store):
    k_int8, k_scale, v_int8, v_scale = store
    layer.keys = dequantize_int8(k_int8, k_scale, layer.keys.dtype)
    layer.values = dequantize_int8(v_int8, v_scale, layer.values.dtype)


def evaluate_under_int8_cache_v2(model, full_sequence, prompt_len):
    """Realistic INT8 cache: quantize each token exactly once, per-token scale,
    never re-quantize already-stored tokens."""
    logprobs = []
    disagreements = 0
    prompt_ids = full_sequence[:, :prompt_len]
    num_layers = model.config.num_hidden_layers
    int8_store = [None] * num_layers  # [k_int8, k_scale, v_int8, v_scale] per layer

    with torch.inference_mode():
        outputs = model(prompt_ids, use_cache=True)
        past = outputs.past_key_values

        for i, layer in enumerate(past.layers):
            int8_store[i] = append_quantized(None, layer.keys, layer.values)
            load_dequantized(layer, int8_store[i])

        for step in range(full_sequence.shape[1] - prompt_len):
            logits = outputs.logits[:, -1, :]
            log_probs = F.log_softmax(logits.float(), dim=-1)

            actual_next_id = full_sequence[:, prompt_len + step: prompt_len + step + 1]
            argmax_id = logits.argmax(dim=-1, keepdim=True)
            if argmax_id.item() != actual_next_id.item():
                disagreements += 1
            logprobs.append(log_probs[0, actual_next_id.item()].item())

            outputs = model(actual_next_id, past_key_values=past, use_cache=True)
            past = outputs.past_key_values

            for i, layer in enumerate(past.layers):
                int8_store[i] = append_quantized(
                    int8_store[i], layer.keys[:, :, -1:, :], layer.values[:, :, -1:, :]
                )
                load_dequantized(layer, int8_store[i])

    return logprobs, disagreements, int8_store


def measure_int8_scheme_bytes(int8_store, model_dtype=torch.float16):
    """(INT8 data + scale bytes, bytes of the same K,V stored in model_dtype).
    This is the size of the compressed representation, not peak VRAM: evaluation also keeps a
    dequantized copy of every layer."""
    int8_scheme_bytes = sum(tensor_bytes(*layer) for layer in int8_store)
    num_values = sum(k_int8.numel() + v_int8.numel() for k_int8, _, v_int8, _ in int8_store)
    return int8_scheme_bytes, num_values * torch.finfo(model_dtype).bits // 8


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16).to(DEVICE)
    model.eval()

    input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids.to(DEVICE)

    full_sequence, fp16_logprobs = generate_fp16_reference(model, input_ids, NUM_NEW_TOKENS)
    prompt_len = input_ids.shape[1]
    int8_logprobs, disagreements = evaluate_under_int8_cache(model, full_sequence, prompt_len)

    int8_v2_logprobs, disagreements_v2, int8_store = evaluate_under_int8_cache_v2(model, full_sequence, prompt_len)
    int8_v2_ppl = math.exp(-sum(int8_v2_logprobs) / len(int8_v2_logprobs))

    int8_scheme_bytes, fp16_equivalent_bytes = measure_int8_scheme_bytes(int8_store, model.dtype)
    real_reduction = fp16_equivalent_bytes / int8_scheme_bytes
    print("\nCompressed K,V size including scale metadata (not peak VRAM):")
    print(f"  FP16-equivalent cache size: {fp16_equivalent_bytes / 1024:.2f} KB")
    print(f"  INT8 scheme size (int8 data + fp32 scales): {int8_scheme_bytes / 1024:.2f} KB")
    print(f"  Storage reduction: {real_reduction:.3f}x  (2x without scales)")

    print(f"\nREALISTIC INT8 (per-token scale, quantize-once) perplexity: {int8_v2_ppl:.4f}")
    print(f"Argmax disagreements (v2), out of {NUM_NEW_TOKENS} steps: {disagreements_v2}")
    print("\nPer-step log-prob (fp16 vs naive-int8 vs realistic-int8):")
    for i, (a, b, c) in enumerate(zip(fp16_logprobs, int8_logprobs, int8_v2_logprobs)):
        print(f"  step {i:2d}: fp16={a:8.4f}  naive_int8={b:8.4f}  v2_int8={c:8.4f}")

    fp16_ppl = math.exp(-sum(fp16_logprobs) / len(fp16_logprobs))
    int8_ppl = math.exp(-sum(int8_logprobs) / len(int8_logprobs))

    print("Generated continuation:", tokenizer.decode(full_sequence[0, prompt_len:], skip_special_tokens=True))
    print(f"\nFP16 cache perplexity on its own greedy continuation: {fp16_ppl:.4f}")
    print(f"INT8-simulated cache perplexity on the SAME continuation: {int8_ppl:.4f}")
    print(f"Argmax disagreements (INT8 vs actual token), out of {NUM_NEW_TOKENS} steps: {disagreements}")

    print("\nPer-step log-prob (fp16 vs int8-simulated):")
    for i, (a, b) in enumerate(zip(fp16_logprobs, int8_logprobs)):
        print(f"  step {i:2d}: fp16={a:8.4f}  int8={b:8.4f}  diff={b - a:+.4f}")


if __name__ == "__main__":
    main()
