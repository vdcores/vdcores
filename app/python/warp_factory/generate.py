"""Greedy batch-one inference using a reusable WarpFactory CUDA graph."""

import argparse
from pathlib import Path
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/warp_factory"))
from inst_generation import ATTENTION_LINKS, GenerationSession, TOKEN_LINKS


class TextGenerator:
    """Load once, then run requests of different lengths on the same session."""

    def __init__(self, model, *, max_context=None, token_link="auto", kv_policy="auto", attention_link="auto"):
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model_name = model
        self.max_context = max_context
        self.token_link = token_link
        self.kv_policy = kv_policy
        self.attention_link = attention_link
        self.session = None

    def _prepare(self):
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa"
        ).eval()
        stops = model.generation_config.eos_token_id
        eos = set(stops if isinstance(stops, (list, tuple)) else [stops])
        eos.add(self.tokenizer.eos_token_id)
        eos.discard(None)
        self.session = GenerationSession(model, self.max_context, eos_token_ids=eos, token_link=self.token_link,
                                         kv_policy=self.kv_policy, attention_link=self.attention_link)
        self.has_eos = bool(eos)

    def generate(self, prompt, *, max_new_tokens=None, ignore_eos=False, chat=False, timings=False):
        """Return completion text. An omitted output limit uses all remaining KV positions."""
        if max_new_tokens is not None and (type(max_new_tokens) is not int or max_new_tokens < 0):
            raise ValueError("max_new_tokens must be a nonnegative integer")
        if chat:
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        ids = self.tokenizer.encode(prompt, add_special_tokens=not chat)
        if not ids:
            if self.tokenizer.bos_token_id is None:
                raise ValueError("An empty prompt requires a tokenizer with a beginning-of-sequence token")
            ids = [self.tokenizer.bos_token_id]
        if max_new_tokens == 0:
            if timings:
                print(f"{len(ids)} prompt tokens, 0 generated tokens, 0 decode steps (no per-token sample)",
                      file=sys.stderr)
            return ""

        before = time.perf_counter()
        if self.session is None:
            self._prepare()
        setup_seconds = time.perf_counter() - before
        available = self.session.max_context - len(ids)
        # Prefill consumes the prompt and produces the first output token.
        remaining = available if max_new_tokens is None else max_new_tokens - 1
        if not 0 <= remaining <= available:
            raise ValueError(f"Prompt and continuation exceed the {self.session.max_context}-position KV cache")

        events = None
        if timings:
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            events = (begin, end)
            begin.record()
        first = self.session.prefill(ids)
        if timings:
            end.record()
            end.synchronize()
            prefill_ms = begin.elapsed_time(end)
        if self.has_eos and not ignore_eos and remaining:
            decoded = self.session.decode_until_eos(remaining, timing_events=events)
        else:
            if timings:
                begin.record()
            decoded = self.session.decode(remaining)
            if timings:
                end.record()
        result = torch.cat((first, decoded)).tolist()
        if timings:
            count = decoded.numel()
            decode_ms = begin.elapsed_time(end) if count else 0.
            rate = f"{decode_ms/count:.4f} ms/decode token" if count else "no per-token sample"
            print(f"{len(ids)} prompt tokens, {len(result)} generated tokens, setup {setup_seconds:.2f} s, "
                  f"prefill through first token {prefill_ms:.2f} ms, "
                  f"{count} decode steps in {decode_ms:.2f} ms ({rate})", file=sys.stderr)
        return self.tokenizer.decode(result, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", help="Prompt text. Pass - to read from stdin.")
    parser.add_argument("--model", required=True, help="Local checkpoint or Hugging Face model ID")
    parser.add_argument("--max-context", type=int, help="KV positions to reserve (default: model context window)")
    parser.add_argument("--kv-policy", default="auto",
                        help="Live KV layout name, a tuned JSON profile or auto for the measured H100 schedule")
    parser.add_argument("--attention-link", choices=ATTENTION_LINKS, default="auto",
                        help="Select the attention handoffs independently of the sampler and dense connections")
    parser.add_argument("--token-link", choices=TOKEN_LINKS, default="auto",
                        help="Sampler to next embedding connection. Atomic requires a standalone embedding (1B).")
    parser.add_argument("-N", "--max-new-tokens", type=int,
                        help="Optional output limit including the first token. Defaults to EOS or full context.")
    parser.add_argument("--ignore-eos", action="store_true", help="Generate exactly -N tokens or fill the context")
    parser.add_argument("--chat", action="store_true", help="Format the prompt as a user message")
    parser.add_argument("--timings", action="store_true", help="Write stage timings to stderr")
    args = parser.parse_args()
    if args.max_new_tokens is not None and args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be nonnegative")
    if args.max_context is not None and args.max_context < 1:
        parser.error("--max-context must be positive")
    text = sys.stdin.read() if args.prompt == "-" else args.prompt
    generator = TextGenerator(args.model, max_context=args.max_context, token_link=args.token_link,
                              kv_policy=args.kv_policy, attention_link=args.attention_link)
    try:
        print(generator.generate(text, max_new_tokens=args.max_new_tokens, ignore_eos=args.ignore_eos,
                                 chat=args.chat, timings=args.timings))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
