# PR #8274 (SenseNova-U1.5 NPU 支持) v0.35.0rc1 验证报告

- **日期**: 2026-12-26
- **对象**: `sensenova_pr8274_v035.patch`（PR #8274 @ d204e66b 对 v0.35.0rc1 的移植）
- **环境**: 71.10.29.138 / 容器 `vllm-omni-0.35.0`（镜像 `quay.nju.edu.cn/ascend/vllm-omni:v0.35.0rc1`，源码树 `/vllm-workspace/vllm-omni` @ `v0.35.0rc1-29-gbd7b9d822`）
- **硬件**: Ascend 910B3 64GB × 1（davinci0；按用户指示最终单卡验证）
- **模型**: `/home/ljy/pr8274_v035_verify_pkg/SenseNova-U1.5-8B-MoT`（8 分片 safetensors + tokenizer，33G）
- **服务**: `vllm serve <weights> --omni --port 8091 --served-model-name sensenova-u1`（cfg_parallel=1 单卡）

## 结论

**验证通过。** PR #8274 在 v0.35.0rc1 容器内应用干净、单测全绿、E2E 全部请求成功，新增的 64 图准入在真实服务路径上正确拒绝越界请求。

| 验证项 | 结果 |
|---|---|
| Patch 应用 | ✅ 干净落地，8 文件 md5 与包内 `files/`、`files_optional/` 完全一致 |
| CPU 单测（掩码契约/像素预算/注册表） | ✅ 11/11 通过 |
| NPU 融合 RMSNorm+RoPE 单测（davinci0） | ✅ 32/32 通过（16 种 seq_len × bf16/fp16，与 PyTorch 参考逐元素容差内一致） |
| E2E t2i（包内 t2i_req.json） | ✅ 200，2048×2048×50 步 51.4s，图像非空白（RGB std 42~58） |
| E2E t2i think（包内 t2i_req_think.json 原样） | ⚠️ 200 但 think 未生效（见发现 1） |
| E2E t2i think（`extra_params.think=true`） | ✅ think 路径执行（同参数耗时 43.1s vs 5.8s，输出图像随之不同） |
| E2E edits 2 张参考图 | ✅ 200，1024×1024，6.1s，多图管线正常 |
| E2E edits 65 张参考图 | ✅ 400 拒绝：`Received 65 input images. At most 64 images are supported by this model.`（准入上限按 `SENSENOVA_U1_MAX_INPUT_IMAGES=64` 生效） |

## 1. Patch 应用

```
cd /vllm-workspace/vllm-omni && git apply sensenova_pr8274_v035.patch   # APPLY_CHECK_OK → APPLIED
```

- 变更：8 文件，+786 / -17（4 个新测试 + `npu_fused_rmsnorm_rope.py` 新模块 + 3 个既有文件修改）
- 落地后逐文件 md5 与包内快照**全部一致**（`model_metadata.py` 与 `files_optional/` 一致；pipeline / transformer / fused op / 4 个测试与 `files/` 一致）
- 应用后的完整 diff 存档：`verify_results/applied_pr8274.diff`
- 注：git bundle 依赖前置 commit（3c25397f…）无法独立 clone，验证以 patch 为准；md5 对照已覆盖等价性

## 2. 单元测试

| 文件 | 标记 | 结果 |
|---|---|---|
| `test_sensenova_u1_causal_mask.py` | cpu | 5/5（含 CPU 上 monkeypatch 强制走 NPU 分支的 dtype 契约测试） |
| `test_sensenova_u1_image_budget.py` | cpu | 4/4（64 图上限 = 4096²/512²；ceil 越界回退 floor 精确结果 128×2016 / 32×4096 等全部钉住） |
| `test_sensenova_u1_registry.py` | cpu | 2/2（注册表 supports_multimodal_inputs=True、max=64；model_index 解析+enrich） |
| `test_sensenova_u1_npu_fused_rmsnorm_rope.py` | npu(910B3 实测) | 32/32（seq_len 1→4096 × bf16/fp16，`npu_qk_norm_rope` vs PyTorch 参考） |

运行方式：CPU 组 `ASCEND_RT_VISIBLE_DEVICES=` 隐藏 NPU 运行；NPU 组在 davinci0 上运行。
注：容器缺 `pytest-asyncio`（conftest 插件），已 `pip install pytest-asyncio==1.5.0` 后运行（仅测试依赖，不影响推理栈）。

## 3. E2E

服务命令（单卡、本地权重）：

```bash
ASCEND_RT_VISIBLE_DEVICES=0 vllm serve /home/ljy/pr8274_v035_verify_pkg/SenseNova-U1.5-8B-MoT \
  --omni --port 8091 --served-model-name sensenova-u1
```

客户端：`verify_results/e2e_client.py`；逐项结果明细：`verify_results/e2e_results.json`；产出图：`verify_results/*.png`。

关键观察：

1. **NPU 注意力后端与掩码契约**：服务日志确认 `Resolved diffusion attention backend 'FLASH_ATTN'`（mindiesd 平台默认）。PR 修改后 NPU 上掩码为 bool True=attend（`create_block_causal_mask` / `create_prefix_causal_mask`），t2i 与多图 edits 输出正常、无告警回退（无 `Fused NPU qk norm rope unavailable` 告警）→ 融合算子路径实际生效。
2. **think 模式**：同 seed/尺寸/步数（1024×1024, 20 步）对照，`extra_params.think=true` 43.1s vs 关闭 5.8s，+37s 为 LLM 思考解码；输出图像不同（条件序列含 think 文本）。`/v1/images/generations` 响应中 `cot_output` 为 null（思考文本仅经 chat 路径的 metrics.think_text 透出）。
3. **像素预算/准入**：65 图 edits 在服务端 0.0s 内 400 拒绝，错误信息与 PR 的准入实现一致；2 图 edits 正常出图。

## 4. 发现与建议（不阻塞合入）

1. **包内 `t2i_req_think.json` 的顶层 `extra_args` 在 images API 上不生效**（⚠️ 示例文档问题，非 PR 代码缺陷）：`ImageGenerationRequest` 为 `extra="allow"`，顶层未知字段进 `model_extra`，但单阶段路径只透传 `extra_params`（`api_server.py` generate_images: `extra_args = {**gen_params.extra_args, **(request.extra_params or {})}`）。原样发送时响应与关闭 think 的基线逐字节相同（同 seed）。**建议**：示例 JSON 改为 `"extra_params": {"think": true}`，或单阶段路径同时透传 `model_extra`。
2. **容器 `/etc/hosts` 缺 `127.0.0.1 localhost`**：导致 torch.distributed c10d rendezvous 反复重试（`IPv6 network addresses of (localhost …) gai error -2`）。已向容器 /etc/hosts 追加修复（多卡 TP/HCCL 前置条件）。
3. **双卡并行备忘**：`--tensor-parallel-size 2`（README 示例）两卡 TP 在该容器未能走到 HCCL 即在 c10d 卡住（hosts 问题，修复后未复测）；`--cfg-parallel-size 2`（用户建议的策略，pipeline 已实现 `CFGParallelMixin`）在 dummy run 的 `hcclGetRootInfo` 处失败（error 19, call network api fail，容器 HCCL 组网环境问题，未继续排查）。单卡验证不受影响；如需双卡请先解决容器内 HCCL 网络检测（对照宿主机 dsv41 容器的挂载/env）。
4. 服务启动时 `trust_remote_code` 提示重试后自行通过，无碍。

## 5. 产物清单（`verify_results/`）

| 文件 | 说明 |
|---|---|
| `REPORT.md` | 本报告 |
| `applied_pr8274.diff` | 应用后的完整 git diff |
| `e2e_results.json` / `e2e_results.log` | E2E 逐项结构化结果 |
| `t2i_2048.png` | t2i 基线输出（2048×2048） |
| `t2i_think_top_extra_args.png` | 包内 think JSON 原样请求输出（与基线同图，think 未生效证据） |
| `t2i_think_extra_params.png` | think 生效路径输出 |
| `edits_2refs_out.png` / `edits_images/` | 2 图 edits 输出 / 65 张参考图素材 |
| `server.log` | 服务完整日志 |

## 6. 复现

```bash
# 容器内
cd /vllm-workspace/vllm-omni && git apply /home/ljy/pr8274_v035_verify_pkg/sensenova_pr8274_v035.patch
pip install pytest-asyncio
ASCEND_RT_VISIBLE_DEVICES= python3 -m pytest tests/diffusion/models/sensenova_u1/test_sensenova_u1_{causal_mask,image_budget,registry}.py -v
ASCEND_RT_VISIBLE_DEVICES=0 python3 -m pytest tests/diffusion/models/sensenova_u1/test_sensenova_u1_npu_fused_rmsnorm_rope.py -v
ASCEND_RT_VISIBLE_DEVICES=0 vllm serve /home/ljy/pr8274_v035_verify_pkg/SenseNova-U1.5-8B-MoT --omni --port 8091 --served-model-name sensenova-u1
python3 /home/ljy/pr8274_v035_verify_pkg/verify_results/e2e_client.py
```

验证后服务已停止，NPU 0 显存已释放（3.4GB 基线）。
