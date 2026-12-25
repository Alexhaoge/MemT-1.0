# Ascend A5 round 2: route-C accuracy/performance and BF16 backbone feasibility

> 本文件是第二轮实机记录（2026-12-26 05:08–06:10 GMT+8）。文中 memt-a5-adapt/... 路径是内部交付工作区的证据位置，不随本仓库分发；对应数据摘要已保留在正文。

# 36 · 方案 C 精度/性能实测与 BF16 主干方案可行性（A5 实机第二轮）

> 时间：2026-12-26 05:08–06:10 GMT+8；机器 `A5 实机节点（下文称 69）`，8×Ascend950DT（98,304 MiB HBM/卡）；镜像 `swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.3.0.P250-950-20261224`（SGLang `1.0.2.dev826+g85f2e2f55`、torch_npu 2.13.0.post1）。
> 权重：`/models/MemT-1.0-Flash` → NFS `NFS 上的 MemT-1.0-Flash 副本`（537GB；NFS 单流约 40–51MB/s，故没有重新拷贝完整 537GB；C-a 只把 7.2GB memory 分片复制到本地，BF16 减层只复制 68.35GB 子集）。原始 DSV4 权重 `/models/DeepSeek-V4-Flash-0731` 未动。
> 说明：第一轮已完成 C-a/C-b 的功能验证（docs/35）。本轮因 69 上 537GB 本地副本已在第一轮清理时按要求删除，NFS 读完整 537GB 需 ~3 小时，**未在剩余窗口内重新加载完整 43 层 C-b 做全量精度/性能**；本轮全量精度/性能测的是 **C-a（官方 DSV4 低精度主干 + BF16 MemT memory）**，并用**减层模型**完成 BF16 主干可行性及 MXFP8 vs BF16 的减层量化对比。

## 0. 结论速览

| 项目 | 结果 |
|---|---|
| **C-a 全模型精度（vs 原生 baseline，8 prompt / 256 output tokens）** | **未达到 POC 类似门限**：prompt ids 8/8 相同，greedy 输出仅 **1/8 prompt 完全一致**；token 一致率 **67/256 = 26.17%**（共同前缀 65/256=25.39%）；input logprob overall rel L2 **5.90%**（>5%）；output logprob 共同前缀 overall rel L2 **14.73%**（>5%），max abs 0.4875。详见 §2。 |
| **C-a 性能（vs 原生 baseline）** | 当前原型明显慢：short_seq_32 0.793s→8.709s（~11× 慢，40.37→3.67 tok/s）；medium_seq_64 2.226s→18.034s（~8.1×）；并发 4×2 wall 4.904s→139.724s、聚合 **104.4→3.664 tok/s（~28.5× 低）**；C-a 实际 `running-req=1` 串行、graphs 禁用。详见 §3。 |
| **BF16 主干完整 43 层 + memory** | **判定不可行（未实跑 OOM）**：每 rank 常驻约 **87.41 GiB**（lm_head 全复制口径；分片口径 86.42 GiB），可用 91.75 GiB 仅余 4.3–5.3 GiB，未计 KV/激活/通信/临时缓冲；`--mem-fraction-static 0.60` 的 57.6 GiB 预算更容不下 78.2 GiB BF16 主干。 |
| **BF16 主干减层可行性（层 0..4，5 层，含 memory 层 4）** | **PASS**：8 rank 加载 BF16 主干（`Load weight end 3.68–4.07s, mem usage=14.04GB/rank`），`INSTALLED memory tensors=15 layers=1 wo_a_dtype=torch.bfloat16 shadow=0 quant_config=None pool=128MiB`；health 200；q0→commit:16→q1 成功，r0 `mem_read 9（4 非零，max_absmax 2.890625）`、`inject 19（4 非零，max_delta 1.368164）`，q0/q1 logprob max|Δ|=0.2587。**仅可行性，不代表完整 43 层质量/性能**。详见 §4。 |
| **减层 MXFP8 vs BF16 对比（5 层）** | 4 个 raw token-id prompt、greedy 16 tokens：token 一致率 **22/64=34.375%**（exact 1/4）；logprob rel L2（全部位置）**0.6866**（RMS abs 0.949）；仅 token 一致位置 rel L2 **0.1398**；BF16 mean 0.6325s / 25.30 tok/s vs MXFP8 mean 0.6780s / 23.60 tok/s（batch1、单次、无稳态预热）。**仅减层 smoke，不可外推完整 43 层。** |

## 1. 本轮环境/资源过程（如实）

- 05:13 恢复 C-a 环境时发现 `/models/MemT-1.0-Flash` 为指向 `/mnt/share/...` 的 symlink，容器未挂载 `/mnt/share` → 在 `c/run_ca.sh` 加 `-v /mnt/share:/mnt/share:ro`。
- 随后发现 8 rank 各从 NFS 读 7.2GB memory（合计 57.6GB，40–51MB/s）会拖 ~19 分钟；lead 停 C-a，将两个 memt shards 复制到本地 `c/memory/`（05:27:30 完成），再重启 C-a；期间临时暂停 BF16 代理的 NFS 复制约 83 秒（无数据丢失）。
- C-a 最终 05:27:48 启动；05:32:51 首次 ready。05:33 第一次 capture 因 `top_logprobs_num=1` 触发 SGLang Triton `row_logsumexp_topk` kernel 的 BiShengIR 编译失败（`Failed to run buildFinalHIVMPipeline`，非 OOM/非 memory）→ 从 `eval_capture.py` 移除 `top_logprobs_num`（保留 `return_logprob=True, logprob_start_len=0`），05:34:37 重启 C-a，05:39:31 health 200；最终 capture/bench 均成功。失败日志单独归档 `*toplogprobs_crash*`。
- C-a 服务期 HBM 约 69,592–70,065 MB/卡；权重加载 24–30s、`mem usage=38.79GB`；8 rank 均 `INSTALLED memory tensors=300 layers=20`（wo_a FP8 + 20 层 BF16 shadow）。
- baseline 05:47:05 启动，05:52:10 ready；`mem usage=28.32GB`，服务期 HBM 82,330–82,734 MB/卡（graphs 开启）；capture/bench 全部成功。
- 两个容器均已 `docker rm -f`，05:53:18 NPU 释放；之后 BF16 减层/C-b 减层实验使用 NPU，06:04 前全部停止。

## 2. C-a 全模型精度实测（vs 原生 baseline）

**口径**：8 个固定 prompt；`/generate` greedy `max_new_tokens=32`、`temperature=0`、`top_k=1`、`return_logprob=True`、`logprob_start_len=0`、`routed_dp_rank=0`；两边同一官方 tokenizer，prompt ids 8/8 完全一致（142 prompt tokens，其中 134 个有可比较 input logprob）；输出均 32 tokens、finish_reason=length、dp_rank=0。`rel_l2 = sqrt(sum((a-b)^2)/sum(a^2))`，a=baseline、b=C-a，raw logprobs。输出主指标取**共同 token 前缀**；分叉后上下文不同，全部对齐位置仅作次要参考。
**声明**：这是 C-a（官方 DSV4 FP8/FP4 + BF16 memory，graphs 禁用、零状态 hooks）相对原生 baseline（graphs 开启）的**工程精度**；不是 C-b MXFP8 vs BF16 的量化精度，也不是 MemT 质量评测。

### 2.1 总体结果

| 指标 | 结果 |
|---|---|
| prompt token ids 完全一致 | **8/8**（142 tokens） |
| greedy 输出 ids 完全一致 | **1/8**（仅 `writing`，32/32） |
| 输出共同前缀长度合计 | 65 / 256（**25.39%**） |
| 全部对齐位置 token 匹配 | 67 / 256（**26.17%**） |
| **input logprobs**（n=134） | overall rel L2 **0.05902（5.90%）**；per-prompt mean 5.48% / median 5.03% / min 3.48% / max 7.82%；max abs diff **1.5748**；mean abs 0.1666 |
| **output logprobs 共同前缀**（n=65，7 prompts） | overall rel L2 **0.14732（14.73%）**；per-prompt mean 12.99% / median 11.60% / min 0.87% / max 24.32%；max abs diff **0.4875**；mean abs 0.0651 |
| 次要参考：输出全部对齐位置（n=256，分叉后上下文不同） | overall rel L2 0.77066（77.07%）；max abs 2.5284 |

**对照 POC 类似门限**（logprob 相对 L2 <5%、token 一致率 ≥99%）：本轮 **input logprob 5.90% 超 5%；输出共同前缀 14.73% 超 5%；token 一致率 26.17% 远低于 99%** → **按该口径 C-a 当前配置未通过精度门限**。不能据此宣称方案 C 精度达标；需要进一步隔离差异来源（C-a graphs 禁用/eager vs baseline graph、Route-C 零状态 memory hooks、20 层 wo_a BF16 shadow、不同 KV/调度参数）后再判断是配置差异还是实现问题。两边均固定 `routed_dp_rank=0`，本次 DP rank 不是差异来源。
- 补充观察：首个生成 token 在 7/8 prompt 上相同，首 token logprob 绝对差 0.021–0.282；随后逐 token 分叉，说明差异从首步已存在并累积，并非仅个别后段 token 的 near-tie。
- 旧证据（第一轮）：同一 C-a 服务内 `q0_zero_state` 与普通 `stock` 请求 ids+logprobs 完全一致（max diff 0.0）；说明 memory 零状态 hooks 在**同配置内**不改计算，但不等于与 baseline graph 路径一致。
- 逐 prompt 表/原始 JSON：`memt-a5-adapt/artifacts/route-c-precision-perf/{capture_baseline.json,capture_ca.json,precision_summary.json/.txt}`；笔记 `notes/remote-eval.md`。

## 3. C-a 全模型性能实测（vs 原生 baseline）

**口径**：`POST /generate`，greedy，client wall-clock；全部 `routed_dp_rank=0`；短请求合成 micro-benchmark（非生产）。C-a：`--disable-prefill/decode-cuda-graph`、`--mem-fraction-static 0.60`、`--max-running-requests 8`、`--chunked-prefill-size 8192→1024`、`MEMT_MEMORY_OPS=torch`；baseline：graphs 开启（decode bs 1/2/4、prefill breakable 128）、`mem-fraction-static 0.73`、`max-running-requests 32`、`chunked-prefill 16384`。所有请求 ok、0 error；两边 prompt/completion token 数一致（short 12→32、medium 216→64）。

| Case | Baseline mean/median/p95 (s) | C-a mean/median/p95 (s) | Baseline out tok/s | C-a out tok/s | 倍率 |
|---|---|---|---|---|---|
| `short_seq_32`（5 次） | 0.793 / 0.783 / 0.813 | **8.709 / 8.713 / 8.809** | 40.37 | **3.67** | baseline ~11.0× 更快 |
| `medium_seq_64`（3 次） | 2.226 / 1.843 / 2.999 | **18.034 / 17.722 / 18.745** | 30.31 | **3.55** | baseline ~8.1× 更快（median 9.6×） |
| `medium_conc4_64`（4 workers×2=8） | mean 2.451 / median 2.451 / p95 2.965；wall **4.904s** | mean 56.725 / median 69.382 / p95 70.301；wall **139.724s** | 聚合 **104.405 tok/s** | 聚合 **3.664 tok/s** | baseline 聚合 ~**28.5×** |
| `memt_query_seq_64`（3 次，C-a 零状态 memory query；baseline 该 rid 仅普通请求参考） | 1.847 / 1.848 / 1.850 | **22.000 / 22.053 / 22.102** | 34.65 | **2.91** | baseline ~11.9× 更快 |

- **并发串行**：C-a 8 条并发请求 elapsed 为 17.6/34.9/52.1/69.5/69.3/69.8/70.3/70.3s，服务日志 `Prefill #new-seq: 1, queue-req: 3, npu graph: False`、`Decode #running-req: 1`（尽管 `max_running_requests=8`）；baseline 同 case elapsed 1.94–2.97s、`Decode #running-req: 4, npu graph: True`。因此聚合差距包含 C-a 串行 admission 与 baseline batch 4 的调度差异。
- **归因边界**：C-a 性能差距混合了 graphs 禁用（最大因素之一）、纯 torch memory 操作、零状态 hooks 开销、较小 KV/mem_fraction 与串行 admission；未做逐项消融，不能直接把 11×/28.5× 全归因于某一个因素。但**当前 C-a 原型配置远不具备生产吞吐/延迟**是明确结论。
- 原始数据：`artifacts/route-c-precision-perf/{bench_baseline.json,bench_ca.json,perf_summary.json/.txt,serve_ca.log,serve_baseline.log,ca_eval.log,baseline_eval.log}`；笔记 `notes/remote-eval.md`。

## 4. BF16 主干方案可行性（减层）

### 4.1 完整 43 层 BF16 + memory：判定不可行

仅读所有 safetensors header 精确累加（未读 537GB 权重、未实跑 OOM）：
- 总 536.406 GiB = experts 516.000（EP8 → **64.500 GiB/rank**）+ dense 11.712 + embed/lm_head/norm 1.973 + **memory 6.722**；StatePool（1 session+1 commit）2.5 GiB。
- 每 rank 常驻 **约 87.41 GiB**（lm_head 全复制口径；DP 分片口径约 86.42 GiB）；可用 91.75 GiB 仅余 **4.34–5.33 GiB**，尚未计 KV cache、激活、通信缓冲、加载/格式转换临时张量；`--mem-fraction-static 0.60`（57.6 GiB 预算）连 BF16 主干约 78.2 GiB 都放不下。
- 交叉验证：完整 C-b MXFP8 load 后 `mem usage=46.90GB/卡`、avail 44.03GB；BF16 主干比之多约 31.28 GiB，再加 memory+StatePool 9.22 GiB 仅剩约 3.5 GiB，无法容纳 KV/工作区。
- **结论**：完整 43 层 BF16 主干 + BF16 memory 在 69 单机 8×96GB、attn-dp8（attention TP1）下不可行；需更多卡/更大 HBM、或减层/量化/分片方案。未尝试完整 OOM（避免无谓读 537GB）。

### 4.2 减层方案与 CPU 预检

- 保留 **层 0..4（5 层，含 memory 层 4）**，`memt.layers=[4]`；native shim config：`architectures=['DeepseekV4ForCausalLM']`、`model_type=deepseek_v4`、`num_hidden_layers=5`、`num_hash_layers=3`、`layer_types=[sliding,sliding,compressed,heavily,compressed]`、`mlp_layer_types=[hash,hash,hash,moe,moe]`、`compress_ratios=[0,0,4,128,4]`、`expert_dtype=bf16`、`n_group/topk_group=8/8`、`num_nextn_predict_layers=0`。
- 权重子集：**68,345,856,360 bytes ≈ 63.65 GiB** 有效 tensor（160 source keys → online_feed 映射 **3975 native targets + 15 个 layer4 memory 张量**；model-00001..00004 原样、model-00005 去掉 7 个 layer5 边界张量、memt 过滤为 layer4 的 15 张量 360.86MB）。NFS→本地复制 05:19:45–05:48:40（约 30–35MB/s；期间与 C-a 读取竞争）。
- CPU 预检 PASS：ModelConfig parse（quantization=None、dtype=bf16、5 层、memt [4]）；online_feed 真实读取全张量 feed（3975 targets、15 memory、dtype/shape 匹配）。日志在 `artifacts/bf16-feasibility/remote-evidence/logs/`。

### 4.3 BF16 减层 NPU 实机结果（**PASS，可行性**）

- 容器 `memt-c-bf16`，port 30030，`--dtype bfloat16` 且**无 `--quantization`**，`SGLANG_DSV4_FP4_EXPERTS=0`、`SGLANG_OPT_FP8_WO_A_GEMM=False`、`SGLANG_OPT_FUSE_WQA_WKV=0`、`MEMT_ROUTE_C_FEED=online`、`DEFER_INSTALL=0`、graphs 禁用；启动 05:53:45 → ready 05:58:12（主要耗时首次 JIT 编译约 4 分钟）。
- 加载：8 rank `Load weight end elapsed=3.68–4.07s, avail mem=76.63–76.91GB, mem usage=14.04GB`；Engine `load_weight=4.07s, kv_cache_allocation=1.66s, scheduler_e2e=16.85s, tokenizer_e2e=29.83s`；运行时 HBM **72,395–73,031 MB/98,304 MB**（含 0.60 KV 池）。
- 8 rank 全部 `INSTALLED memory tensors=15 layers=1 wo_a_dtype=torch.bfloat16 shadow=None(0 layers, None) use_npu_arch35_mxfp8_wo_a=False quant_config=None runtime=AutoSessionRuntime pool_bytes=134217728`（StatePool 实际 **128 MiB**，非完整模型 2.5 GiB）。
- 请求（`test_route_c.py --port 30030`）：q0/commit:16/q1 均 HTTP 200；q0 非空 `[52558,17741,63082,55560]`；commit 16 tokens 写入并 `route-C auto-published commit session=rc transaction=rctx-c1`；q1 非空。q0→q1 同 token logprob 变化 **max|Δ|=0.258674、mean|Δ|=0.086182**（greedy ids 未翻转，但 logits 被 memory 注入改变）。
- Evidence（r0）：`mem_read` **9 次、4 非零、max_absmax=2.890625**；`inject` **19 次、4 非零、max_delta=1.3681640625**、`delta_nonzero=98,084`、全部 finite；最后 `step_end sessions.rc.slot=1, layer4 absmax=1.75195, nonzero_layers=1`；r1–r7 install 成功但无 mem_read（session 绑定 r0）、inject delta=0，无 NaN/错误。
- **结论**：BF16 主干（不量化）+ BF16 MemT memory 的加载/前向/真实 commit→query 读/写/注入在减层 5 层模型上同时工作；**仅可行性**，不代表完整 43 层模型质量或性能。

### 4.4 减层 MXFP8 vs BF16 对比（可选 smoke，已做）

- 同一 5 层 shim，`memt-c-cb-reduced`（port 30031，`--quantization mxfp8`，DEFER_INSTALL=1）：05:59:12 启动 → 06:03:37 ready；load 3.93–4.14s、`mem usage=9.61GB/rank`（安装前）；INSTALLED quant_config=mxfp8、pool=128MiB；运行时 HBM 73,167–73,476MB。
- 4 个固定 raw token-id prompt、greedy 16 tokens、ignore_eos：
  - **token 一致率 22/64 = 34.375%**（exact match 1/4）；
  - **logprob rel L2（全部位置）= 0.68657**（RMS abs 0.94937）；仅 token 一致位置 rel L2 = **0.13976**；
  - BF16 mean **0.6325s / 25.30 tok/s** vs MXFP8 mean **0.6780s / 23.60 tok/s**（batch1、单次、无明显稳态预热；MXFP8 在 5 层小模型上略慢，不能外推 43 层）。
- 结果/脚本：`artifacts/bf16-feasibility/remote-evidence/logs/{eval_bf16.json,eval_mxfp8.json,compare_bf16_vs_mxfp8.json/.log}`；笔记 `notes/remote-bf16.md`。
- **边界**：5 层截断模型不是完整可用语言模型（缺少后 38 层），精度差异主要反映减层/量化数值敏感性，不能作为完整 MemT MXFP8 精度结论；但说明该量化路径需要更完整的精度评测，不能仅凭功能跑通判定精度达标。

## 5. 清理状态（已完成，06:08 GMT+8）

- 容器：`memt-c-ca`、`memt-c-baseline`、`memt-c-bf16`、`memt-c-cb-reduced` 均已 `docker rm -f`；`docker ps -a | grep '^memt-c'` 为空；`npu-smi` 8 卡无运行进程，HBM 回落至 **4,816–4,830MB/卡**（空闲基线）。
- 69 本地中间权重/目录：BF16 减层子集 68.35GB、C-a 本地 memory 副本 7.2GB、代码副本 `MemT-1.0/`、`c/`、`code/`、`eval/`、`quant/`、`smoke/`、`baseline/`、`bf16/`、NFS symlink 及临时 tar/bundle 均已删除；`/models` 仅保留 `final-evidence/` 两个小归档（`a5-69-final-evidence.tgz` 680KB + `a5-round2-evidence.tgz` 186KB，共 **876KB**）；`/home` 可用 **5.1TB（47%）**。
- **NFS `NFS 上的 MemT-1.0-Flash 副本`（537GB）与 78 `另一台机器上的 MemT-1.0-Flash 源权重` 源权重、69 `/models/DeepSeek-V4-Flash-0731`、79 镜像均未删除/未修改**。
- 本机 artifacts：`artifacts/route-c-precision-perf/`、`artifacts/bf16-feasibility/`、`artifacts/a5-69-final-evidence/`；notes：`remote-eval.md`、`remote-bf16.md`。测试期间临时加入 69 的 SSH 公钥已在收尾时移除（authorized_keys 18→17 行）；最终经 78→69 复核 `No running processes found in NPU 0..7`、无 `memt-c-*` 容器。

## 6. 建议/未验证

1. **精度**：C-a 当前未过 POC 类似门限（input logprob 5.9%、token 26.2%）；下一步需做消融：baseline 关 graph vs C-a、C-a 去掉 memory hooks/零状态、C-a 去掉 wo_a shadow、固定同一 DP rank；确认是 graph/eager 数值差异还是实现问题。随后按 POC 的 teacher-forcing 口径（baseline 生成 256 tokens 回填）重测，并用更多 prompt/长上下文。
2. **C-b 完整精度/性能**：本轮因 537GB 本地副本已清理、NFS 仅 40–51MB/s，未在窗口内重载完整 C-b；需在磁盘/网络更充裕时重跑完整 C-b 的精度/性能（可复用 `run_cb_online.sh`，把权重预置本地或更高带宽 NFS）。
3. **性能**：当前 C-a 原型因 graphs 禁用 + 纯 torch memory + 串行 admission 远低于 baseline（~8–28×）；要接近生产需恢复/适配 graph capture、优化 memory 算子（NPU kernel 下沉）、解决并发串行 admission（当前 C-a `running-req=1`）并调 mem_fraction/KV。
4. **BF16**：完整 43 层在 8×96GB 不可行（87.4 GiB 常驻/卡 + KV/激活）；减层 5 层仅验证可行性。若需完整 BF16，需要更大 HBM/更多卡/降低 attn-dp 复制或混合方案；减层模型上的 MXFP8 vs BF16 数值差异较大，需完整模型精度评测后再决定。
