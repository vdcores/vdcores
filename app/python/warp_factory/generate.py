"""Greedy batch-one inference using a WarpFactory CUDA graph."""

import argparse
from pathlib import Path
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/warp_factory"))
from inst_generation import GenerationSession


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", help="Prompt text. Pass - to read from stdin.")
    parser.add_argument("--model", required=True, help="Local checkpoint or Hugging Face model ID")
    parser.add_argument("-N", "--max-new-tokens", type=int, default=64,
                        help="Maximum number of generated tokens")
    parser.add_argument("--ignore-eos", action="store_true", help="Generate exactly -N tokens, including tokens after EOS")
    parser.add_argument("--chat", action="store_true", help="Format the prompt as a user message")
    parser.add_argument("--timings", action="store_true", help="Write stage timings to stderr")
    args = parser.parse_args()
    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be nonnegative")
    text = sys.stdin.read() if args.prompt == "-" else args.prompt
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if args.chat:
        text = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                             tokenize=False, add_generation_prompt=True)
    prompt = tokenizer.encode(text, add_special_tokens=not args.chat)
    if not prompt:
        if tokenizer.bos_token_id is None:
            parser.error("An empty prompt requires a tokenizer with a beginning-of-sequence token")
        prompt = [tokenizer.bos_token_id]
    if args.max_new_tokens == 0:
        print()
        if args.timings:
            print(f"{len(prompt)} prompt tokens, 0 generated tokens, 0 decode steps (no per-token sample)",
                  file=sys.stderr)
        return
    before = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                device_map={"": "cuda"}, attn_implementation="sdpa").eval()
    needed = len(prompt) + args.max_new_tokens - 1
    if needed > model.config.max_position_embeddings:
        parser.error(f"The request needs {needed} input positions, model supports {model.config.max_position_embeddings}")
    stops = model.generation_config.eos_token_id
    eos = set(stops if isinstance(stops, (list, tuple)) else [stops])
    eos.add(tokenizer.eos_token_id)
    eos.discard(None)
    use_eos = bool(eos) and not args.ignore_eos
    remaining = args.max_new_tokens - 1
    session = GenerationSession(model, needed, replay_block=1 if use_eos else max(1, min(8, remaining)),
                                eos_token_ids=eos if use_eos and remaining else ())
    setup_seconds = time.perf_counter() - before
    if args.timings:
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
    first = session.prefill(prompt)
    if args.timings:
        end.record()
        end.synchronize()
        prefill_ms = begin.elapsed_time(end)
    if use_eos and remaining:
        decoded = session.decode_until_eos(remaining, timing_events=(begin, end) if args.timings else None)
    else:
        if args.timings:
            begin.record()
        decoded = session.decode(remaining)
        if args.timings:
            end.record()
    result = torch.cat((first, decoded)).tolist()
    print(tokenizer.decode(result, skip_special_tokens=True, clean_up_tokenization_spaces=False))
    if args.timings:
        count = decoded.numel()
        decode_ms = begin.elapsed_time(end) if count else 0.
        rate = f"{decode_ms/count:.4f} ms/decode token" if count else "no per-token sample"
        print(f"{len(prompt)} prompt tokens, {len(result)} generated tokens, setup {setup_seconds:.2f} s, "
              f"prefill through first token {prefill_ms:.2f} ms, "
              f"{count} decode steps in {decode_ms:.2f} ms ({rate})", file=sys.stderr)


if __name__ == "__main__":
    main()
