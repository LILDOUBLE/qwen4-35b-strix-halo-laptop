#!/usr/bin/env python3
"""Reproducible single-stream benchmark for Qwen4-35B-A3B over OpenAI-compatible API."""

import argparse
import json
import time
import urllib.request


def bench(base_url: str, model: str, name: str, prompt: str, max_tokens: int = 300, enable_thinking: bool = True, temp: float = None):
    if temp is None:
        temp = 0.6 if enable_thinking else 0.2
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "stream": False,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as r:
        data = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    timings = data.get("timings", {})
    usage = data.get("usage", {})
    pt = usage.get("prompt_tokens", 0)
    ct = usage.get("completion_tokens", 0)
    p_tps = timings.get("prompt_per_second", 0.0)
    g_tps = timings.get("predicted_per_second", ct / dt if dt else 0.0)
    print(f"[{name}] prompt={pt} ({p_tps:.1f} tok/s) | gen={ct} ({g_tps:.2f} tok/s) | wall={dt:.2f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b-ud-q4_k_xl")
    args = ap.parse_args()

    bench(args.base_url, args.model, "Warmup", "hi", max_tokens=16, enable_thinking=False, temp=0.0)
    bench(
        args.base_url,
        args.model,
        "Chinese Q&A (think)",
        "请用简洁清晰的中文，分点解释一下为什么大语言模型在长上下文场景下 KV Cache 会成为显存和带宽瓶颈，以及常见的优化思路。",
        max_tokens=300,
        enable_thinking=True,
    )
    bench(
        args.base_url,
        args.model,
        "Code (think)",
        "Write a clean, well-typed Python implementation of an LRU cache using OrderedDict with O(1) get/put and TTL expiration support, plus unit tests.",
        max_tokens=350,
        enable_thinking=True,
    )
    bench(
        args.base_url,
        args.model,
        "Code (no-think)",
        "Write a clean, well-typed Python implementation of an LRU cache using OrderedDict with O(1) get/put and TTL expiration support, plus unit tests.",
        max_tokens=350,
        enable_thinking=False,
    )

    block = (
        "在现代异构计算架构中，统一内存架构（UMA）允许 CPU、GPU 和 NPU 共享同一片高带宽 LPDDR5X 物理内存，"
        "从而避免传统的 PCIe 拷贝开销。对于 MoE 稀疏激活模型而言，Decode 阶段属于典型的 Memory-Bandwidth Bound 场景，"
        "每个 token 仅激活总参数量的一小部分，因此权重压缩率与投机解码的接受长度直接决定了端到端吞吐上限。\n"
    )
    bench(
        args.base_url,
        args.model,
        "5K Long Context (think)",
        (block * 54) + "\n请基于以上内容，用3句话总结 UMA 架构下 MoE 模型 Decode 阶段的加速关键。",
        max_tokens=200,
        enable_thinking=True,
    )
    bench(
        args.base_url,
        args.model,
        "16K Long Context (think)",
        (block * 175) + "\n请基于以上内容，用3句话总结 UMA 架构下 MoE 模型 Decode 阶段的加速关键。",
        max_tokens=200,
        enable_thinking=True,
    )


if __name__ == "__main__":
    main()
