"""Minimal OpenAI-compatible chat server for a base model plus an optional LoRA adapter (transformers).

  python serve_lora.py --adapter ../runs/lora_smoke --name sts-lora     # http://127.0.0.1:8000/v1
  python serve_lora.py --name qwen3-4b-base                              # base model, no adapter

For local play testing on Windows, where vLLM does not run: the agent's llm policy talks to
it exactly as to vLLM (run_agent.py --combat-policy llm --llm-model sts-lora --no-think).
Requests are served one at a time, which is fine for one or two game instances; group
rollouts with many instances should use vLLM on Linux (batching, faster decoding).

Implements POST /v1/chat/completions (messages, temperature, top_p, max_tokens,
chat_template_kwargs; temperature 0 = greedy) and GET /v1/models. The adapter is merged into
the bf16 weights at load time, so a decision costs one forward pass over the prompt plus a
few decoding steps.
"""
import argparse
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch


class Engine:
    def __init__(self, model_id, adapter, max_vram_gb):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, max_vram_gb * 2**30 / total))
        self.tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa")
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        self.model = model.to("cuda").eval()
        self.lock = threading.Lock()

    @torch.no_grad()
    def chat(self, body):
        kwargs = body.get("chat_template_kwargs") or {}
        prompt = self.tok.apply_chat_template(body["messages"], add_generation_prompt=True, tokenize=False, **kwargs)
        ids = self.tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to("cuda")
        temperature = float(body.get("temperature") or 0.0)
        gen = {"max_new_tokens": int(body.get("max_tokens") or 16), "pad_token_id": self.tok.pad_token_id}
        if temperature > 0:
            gen.update(do_sample=True, temperature=temperature, top_p=float(body.get("top_p") or 1.0), top_k=0)
        else:
            gen.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with self.lock:
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **gen)
        new = out[0, ids.shape[1]:].tolist()
        stopped = bool(new) and new[-1] in self.stop_ids()
        text = self.tok.decode(new, skip_special_tokens=True)
        return text, len(ids[0]), len(new), "stop" if stopped else "length"

    def stop_ids(self):
        eos = self.model.generation_config.eos_token_id
        return set(eos if isinstance(eos, list) else [eos])


def make_handler(engine, name):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "local"}]})
            else:
                self._send(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self._send(404, {"error": {"message": "not found"}})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                t0 = time.time()
                text, n_prompt, n_new, finish = engine.chat(body)
                dt = time.time() - t0
            except Exception as e:  # report to the client instead of dropping the connection
                return self._send(400, {"error": {"message": "%s: %s" % (type(e).__name__, e)}})
            print("%s %.3fs prompt=%d new=%d %r" % (time.strftime("%H:%M:%S"), dt, n_prompt, n_new, text[:40]),
                  flush=True)
            self._send(200, {
                "id": "chatcmpl-" + uuid.uuid4().hex[:12], "object": "chat.completion",
                "created": int(time.time()), "model": name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
                "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_new, "total_tokens": n_prompt + n_new},
            })

        def log_message(self, *args):  # the per-request line above is enough
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--adapter", help="LoRA adapter folder (train_lora.py --out)")
    ap.add_argument("--name", default="sts-lora", help="model name reported by the server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-vram-gb", type=float, default=12.0)
    args = ap.parse_args()
    engine = Engine(args.model, args.adapter, args.max_vram_gb)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, args.name))
    print("serving %s%s as %r on http://%s:%d/v1" % (
        args.model, " + " + args.adapter if args.adapter else "", args.name, args.host, args.port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
