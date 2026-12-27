import argparse
import torch
from transformers import AutoModelForCausalLM
from expand_kv import EXPANDED_KV, NATIVE, register_expanded_kv_attention

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
DEVICE = "cuda"
CONTEXT_LENGTHS = [128, 256, 512, 1024, 2048, 4096, 8192, 12288, 16384]
NUM_NEW_TOKENS = 8  # small -- we only care about prefill's peak, plus a couple decode steps


def load_model(attn_implementation):
    register_expanded_kv_attention()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, attn_implementation=attn_implementation
    ).to(DEVICE)
    model.eval()
    print(f"attn_implementation in use: {model.config._attn_implementation!r}")
    return model


def random_prompt(vocab_size, seq_len):
    return torch.randint(low=0, high=vocab_size, size=(1, seq_len), device=DEVICE)


def run_with_cache(model, input_ids, num_new_tokens):
    with torch.inference_mode():
        outputs = model(input_ids, use_cache=True)
        prefill_logits_shape = outputs.logits.shape  # capture before it's overwritten below
        past = outputs.past_key_values
        next_id = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for _ in range(num_new_tokens - 1):
            del outputs  # keep only the KV cache; the last step's logits would count towards the peak
            outputs = model(next_id, past_key_values=past, use_cache=True)
            past = outputs.past_key_values
            next_id = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return prefill_logits_shape


def main(attn_implementation=NATIVE):
    model = load_model(attn_implementation)
    with torch.inference_mode():  # warm-up; the output is not kept
        model(torch.randint(0, model.config.vocab_size, (1, 64), device=DEVICE), use_cache=True)
    torch.cuda.synchronize()

    print(f"{'context':>8}  {'predicted cache-only':>20}  {'prefill logits':>16}  {'actual peak':>14}")
    for seq_len in CONTEXT_LENGTHS:
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()  # avoid reserved-memory buildup accumulating across shapes
            torch.cuda.reset_peak_memory_stats()
            prompt = random_prompt(model.config.vocab_size, seq_len)
            prefill_logits_shape = run_with_cache(model, prompt, NUM_NEW_TOKENS)
            torch.cuda.synchronize()
            peak_mb = torch.cuda.max_memory_allocated() / 1024**2

            predicted_bytes = 2 * 24 * 1 * seq_len * 2 * 64 * 2  # L=24, B=1, H_KV=2, D=64, fp16
            predicted_mb = predicted_bytes / 1024**2

            # Prefill computes logits for EVERY position by default (shape (1, seq_len, vocab_size)),
            # not just the last one -- at Qwen2.5's ~152K vocab this is a real, previously-unmeasured
            # memory cost that scales LINEARLY with seq_len, separate from the O(S^2) attention-score
            # matrix. Reported here so the two candidate explanations for the predicted-vs-actual gap
            # can actually be compared, instead of only ever attributing it to the attention matrix.
            logits_elements = 1
            for d in prefill_logits_shape:
                logits_elements *= d
            logits_mb = logits_elements * 2 / 1024**2  # fp16, 2 bytes/element

            print(f"{seq_len:>8}  {predicted_mb:>18.3f}MB  {logits_mb:>14.1f}MB  {peak_mb:>12.1f}MB")
        except torch.cuda.OutOfMemoryError:
            print(f"{seq_len:>8}  OOM (torch.cuda.OutOfMemoryError) -- this is the real ceiling on this hardware")
            break
        except RuntimeError as e:
            # At the true hardware edge, CUDA can raise a raw driver-level "out of memory"
            # RuntimeError instead of torch's own catchable OutOfMemoryError -- observed
            # directly on this card at the length right after 8192. Only swallow it if it's
            # actually an OOM; anything else is a real bug and should still crash loudly.
            if "out of memory" in str(e).lower():
                print(f"{seq_len:>8}  OOM (raw CUDA RuntimeError, not torch.cuda.OutOfMemoryError) -- real ceiling")
                break
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attn", choices=[NATIVE, EXPANDED_KV], default=NATIVE)
    main(parser.parse_args().attn)
