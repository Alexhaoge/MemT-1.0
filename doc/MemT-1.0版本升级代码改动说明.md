# memt_sglang（MemT-1.0）适配 sglang 1.0.2 改动说明

> 整理时间：2026-12-26
> 基线：git HEAD `8581cb1`（MemT-1.0 原始发布，原生面向 sglang 0.5.16）
> 目标：sglang **1.0.2**（Ascend 镜像 `cann9.2.0-950-20261222`，sglang `1.0.2.dev593+g25411fdb4`）
> 现状：8 个文件改动，+92 / -38

---

## 改动总览

| # | 文件 | 改动量 | 核心原因 |
|---|---|---|---|
| 1 | `__init__.py` | 4 | 版本门对准 1.0.2 |
| 2 | `launch.py` | 30 | 启动参数 / 接口迁移 + cuda_graph_config dict |
| 3 | `models/deepseek/hf_config.py` | 26 | 注入原生 DeepSeekV4 字段默认值 |
| 4 | `runtime/features.py` | 16 | cuda_graph_config dict 兼容 |
| 5 | `runtime/flash_prefill.py` | 27 | cuda_graph_config dict 兼容 |
| 6 | `runtime/hooks.py` | 10 | 工具接口迁移 + alloc_memory_pool 签名 |
| 7 | `runtime/query_chunks.py` | 2 | schedule_policy 迁移（1.0.2 唯一移位接口） |
| 8 | `validation.py` | 15 | ServerArgs 字段集合变化 |

---

## 1. `__init__.py` —— 版本门

```diff
- SGLANG_VERSION = "0.5.16"
- SGLANG_REFERENCE_COMMIT = "fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1"
+ SGLANG_VERSION = "1.0.2.dev593+g25411fdb4"
+ SGLANG_REFERENCE_COMMIT = "g25411fdb4"
```

**原因**：memt_sglang 原生钉死 `sglang==0.5.16`，`require_sglang()` 用 `metadata.version("sglang")` 与 `SGLANG_VERSION` **精确匹配**，不匹配即抛错。目标环境装的是 `1.0.2.dev593+g25411fdb4`，门必须同步。

---

## 2. `launch.py` —— 启动参数 / 接口迁移

### 2.1 DP 注意力 flag
```diff
- _DP_FLAGS = ("--dp-size", "--data-parallel-size")
+ _DP_FLAGS = ("--dp-size", "--data-parallel-size", "--attn-dp-size")
...
  if model == "memt-flash":
-     engine.append("--enable-dp-attention")
+     if not any(a == "--attn-dp-size" ... for a in engine):
+         _dp = _requested_dp_size(engine)
+         if _dp:
+             engine.append(f"--attn-dp-size={_dp}")
```
**原因**：新版 sglang 移除 `--enable-dp-attention`/`--dp-size`，DP 注意力改由 `--attn-dp-size` 表达。memt 的 DP flag 识别要加上 `--attn-dp-size`，`memt-flash` 默认注入改为 `--attn-dp-size=<dp>`。

### 2.2 `cuda_graph_config` dict 化
```diff
- phase = args.cuda_graph_config.prefill
+ _cfg = args.cuda_graph_config
+ phase = _cfg["prefill"] if isinstance(_cfg, dict) else _cfg.prefill
```
**原因**：1.0.2 把 `cuda_graph_config` 从 dataclass 改为 **dict**，`.prefill` 属性访问会炸，需兼容 dict/对象两种形态。

### 2.3 `init_tokenizer_manager` 迁移
```diff
- from sglang.srt.entrypoints.http_server import init_tokenizer_manager
+ from sglang.srt.entrypoints.engine import init_tokenizer_manager
```
**原因**：新版 sglang 把该函数从 `entrypoints.http_server` 移到 `entrypoints.engine`。

### 2.4 deterministic 后端注册降级
```diff
- from sglang.srt.server_args import (add_deterministic_attention_backend_choices, ...)
- add_deterministic_attention_backend_choices(["dsv4"])
...
+ try:
+     from sglang.srt.server_args import (...)
+     add_deterministic_attention_backend_choices(["dsv4"])
+ except ImportError:
+     pass
```
**原因**：`add_deterministic_*` 在新版被移除/改名，不存在时优雅跳过，避免启动即 ImportError。

---

## 3. `models/deepseek/hf_config.py` —— 注入原生 DeepSeekV4 字段默认值

```diff
+ from dataclasses import MISSING as _DC_MISSING
+ from dataclasses import fields as _dc_fields
...
+     engram_layer_ids = ()
+     kv_source_layer_ids = ()
+     index_source_layer_ids = ()
+     compress_ratios = ()
+     engram_num_embeddings = ()
+     quantization_config = None
...
+ def _inject_native_deepseek_defaults():
+     from sglang.srt.configs.deepseek_v4 import DeepSeekV4Config as _Native
+     for _f in _dc_fields(_Native):
+         if _f.name in ("model_type", "architectures") or hasattr(MemTDeepseekV4Config, _f.name):
+             continue
+         if _f.default is not _DC_MISSING: _value = _f.default
+         elif _f.default_factory is not _DC_MISSING: _value = _f.default_factory()
+         else: continue
+         setattr(MemTDeepseekV4Config, _f.name, _value)
+ _inject_native_deepseek_defaults()
```

**原因**：sglang 原生 `DeepSeekV4Config`（Ascend 的 dsv4）带 `engram_layer_ids`、`kv_source_layer_ids`、`compress_ratios`、`quantization_config` 等 MemT 依赖但自有子类缺失的字段。不给默认值，模型加载/校验会因属性缺失失败。改动 = 显式补默认 + 从原生 config **反射注入**全部新字段默认值，跟随上游字段集合变化（避免手工逐个维护）。

---

## 4. `runtime/features.py` —— `sync_graph_config` 兼容 dict

```diff
- phases = {phase: getattr(graph, phase) for phase in ("prefill", "decode")}
+ phases = {phase: (graph[phase] if isinstance(graph, dict) else getattr(graph, phase))
+           for phase in ("prefill", "decode")}
-     if config.backend not in ("disabled", "breakable"):
+     backend = config["backend"] if isinstance(config, dict) else config.backend
...
- args.cuda_graph_config = replace(graph, **phases)
+ if isinstance(graph, dict):
+     graph.update(phases); args.cuda_graph_config = graph
+ else:
+     args.cuda_graph_config = replace(graph, **phases)
```
**原因**：同 2.2，1.0.2 的 `cuda_graph_config` 是 dict：访问、校验、回写都要做 dict/对象双兼容。

---

## 5. `runtime/flash_prefill.py` —— 同款 dict 兼容

- `prefill_identity`：`resolved_prefill.bs/backend` → 兼容 `dict.get("bs"/"backend")`。
- `validate_capture_request`：`args.cuda_graph_config.prefill` 等 → `_cfg["prefill"]`；`phase.backend/bs/max_bs` → dict 访问；`private.cuda_graph_config.prefill = copy(phase)` → `private["prefill"] = ...`。

**原因**：flash-prefill 的图捕获校验读/写 `cuda_graph_config`，1.0.2 改为 dict 后需统一兼容。

---

## 6. `runtime/hooks.py` —— 工具迁移 + 签名跟进

### 6.1 `get_available_gpu_memory` 迁移
```diff
- from sglang.srt.utils.common import get_available_gpu_memory
+ from sglang.srt.utils.device import get_available_gpu_memory
```
**原因**：新版 sglang 把该函数从 `utils.common` 移到 `utils.device`。

### 6.2 `alloc_memory_pool` 加 `draft_parallel_layout`
```diff
- def alloc_memory_pool(self, memory_pool_config=None):
+ def alloc_memory_pool(self, memory_pool_config=None, *, draft_parallel_layout=None):
...
-             return original(self, memory_pool_config)
+             return original(self, memory_pool_config, draft_parallel_layout=draft_parallel_layout)
```
**原因**：新版 `ModelRunner.alloc_memory_pool` 新增 `draft_parallel_layout` 关键字参数；memt 的 hook 是包装原方法，必须透传新参数，否则启动（尤其 draft runner 路径）报 `unexpected keyword argument`。

---

## 7. `runtime/query_chunks.py` —— schedule_policy 迁移（1.0.2 唯一移位接口）

```diff
- from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
+ from sglang.srt.managers.scheduler_components.prefill_admission import AddReqResult, PrefillAdder
```
**原因**：1.0.2 把 `PrefillAdder`/`AddReqResult`（原子提交的 `add_one_req` 钩子所在类）从 `managers/schedule_policy.py` **移到** `managers/scheduler_components/prefill_admission.py`，旧路径已删除。已在 1.0.2 源码核实：新文件含 `class PrefillAdder`/`class AddReqResult`/`def add_one_req`，语义不变。

---

## 8. `validation.py` —— ServerArgs 字段集合变化

### 8.1 移除已删除字段
```diff
  REQUIRED_SERVER_VALUES: - "nnodes"
  DISALLOWED_SERVER_FLAGS: - "smg_grpc_mode"
```
**原因**：新版 `ServerArgs` 不再有 `smg_grpc_mode`，`nnodes` 被 `dist_init_addr`/`node_rank` 取代。校验时 `getattr(args, name)` 会 AttributeError，需从清单移除。

### 8.2 `hasattr` 保护 + `attn_dp_size` 兜底
```diff
  for name in DISALLOWED_SERVER_FLAGS:
-     if getattr(args, name):
+     if hasattr(args, name) and getattr(args, name):
...
  for name, supported in MODEL_SERVER_VALUES[model].items():
-     if getattr(args, name) not in supported:
+     if name == "enable_dp_attention" and not hasattr(args, name):
+         value = getattr(args, "attn_dp_size", 1) > 1
+     else:
+         value = getattr(args, name)
```
**原因**：新版 ServerArgs 字段集合变化，`hasattr` 兜底避免对不存在的字段取属性报错；`enable_dp_attention` 已删除，用 `attn_dp_size > 1` 判定 DP 注意力是否开启。

### 8.3 `tp_size == dp_size` → `tp_size == attn_dp_size`
```diff
- if model == "memt-flash" and args.tp_size != args.dp_size:
+ _attn_dp = getattr(args, "attn_dp_size", getattr(args, "dp_size", 1))
+ if model == "memt-flash" and args.tp_size != _attn_dp:
```
**原因**：MemT-1.0-Flash 要求 attention TP=1（`tp_size == attn_dp_size`）。新版用 `attn_dp_size` 表达 DP 规模，兼容旧 `dp_size` 字段。
