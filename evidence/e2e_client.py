#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E2E 客户端：PR #8274 验证（SenseNova-U1.5-8B-MoT @ vllm-omni v0.35.0rc1 容器）。

覆盖:
  1. /v1/images/generations  t2i_req.json            (2048x2048, 50 steps, seed=42)
  2. /v1/images/generations  t2i_req_think.json      (think=true, 顶层 extra_args)
  3. /v1/images/generations  think=true via extra_params (对照: 确认 think 真正生效)
  4. /v1/images/edits        2 张参考图                (多图准入 < 64, 期望成功)
  5. /v1/images/edits        65 张参考图               (超出 SENSENOVA_U1_MAX_INPUT_IMAGES=64, 期望 400)
"""
import base64
import io
import json
import sys
import time
import urllib.request
import urllib.error

BASE = "http://127.0.0.1:8091"
PKG = "/home/ljy/pr8274_v035_verify_pkg"
OUT = f"{PKG}/verify_results"
IMG_DIR = f"{OUT}/edits_images"


def http(method: str, path: str, *, json_body=None, form=None, files=None, timeout=3600):
    """files: list[(field, filename, bytes, ctype)] — 同名字段可重复(端点 list[UploadFile])。"""
    url = BASE + path
    if files is not None:
        boundary = "----e2eboundary8274"
        chunks = []
        fields = {**(form or {})}
        for k, v in fields.items():
            chunks.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
        for field, fname, data, ctype in files:
            chunks.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{fname}\"\r\n"
                f"Content-Type: {ctype}\r\n\r\n".encode() + data + b"\r\n"
            )
        chunks.append(f"--{boundary}--\r\n".encode())
        body = b"".join(chunks)
        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    else:
        body = json.dumps(json_body).encode() if json_body is not None else None
        headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def check_image(b64: bytes, tag: str) -> dict:
    raw = base64.b64decode(b64)
    from PIL import Image
    import numpy as np
    img = Image.open(io.BytesIO(raw))
    arr = np.asarray(img.convert("RGB")).astype("float32")
    info = {
        "tag": tag,
        "format": img.format,
        "size": img.size,
        "mode": img.mode,
        "mean_rgb": [round(float(arr[..., c].mean()), 2) for c in range(3)],
        "std_rgb": [round(float(arr[..., c].std()), 2) for c in range(3)],
        "bytes": len(raw),
    }
    info["is_blank"] = all(s < 2.0 for s in info["std_rgb"])
    path = f"{OUT}/{tag}.png"
    with open(path, "wb") as f:
        f.write(raw)
    return info


results = []


def record(step, **kw):
    results.append({"step": step, **kw})
    print(json.dumps({"step": step, **kw}, ensure_ascii=False))
    sys.stdout.flush()


# ---- 1: t2i (package JSON verbatim) ----
t0 = time.time()
body = json.load(open(f"{PKG}/e2e/t2i_req.json"))
code, resp = http("POST", "/v1/images/generations", json_body=body)
dt = time.time() - t0
try:
    r = json.loads(resp)
    if code == 200:
        items = r.get("data") or []
        b64 = items[0].get("b64_json") if items else None
        info = check_image(b64, "t2i_2048") if b64 else None
        metrics = r.get("metrics") or r.get("stage_durations")
        record("t2i_basic", http=code, elapsed_s=round(dt, 1), image=info,
               has_metrics=bool(metrics), metrics_keys=list(metrics.keys())[:8] if isinstance(metrics, dict) else None)
    else:
        record("t2i_basic", http=code, error=str(r)[:600], elapsed_s=round(dt, 1))
except Exception as e:
    record("t2i_basic", http=code, parse_error=str(e), body_head=resp[:300].decode(errors="replace"))

# ---- 2: think via package JSON verbatim (top-level extra_args) ----
t0 = time.time()
body = json.load(open(f"{PKG}/e2e/t2i_req_think.json"))
code, resp = http("POST", "/v1/images/generations", json_body=body)
dt = time.time() - t0
try:
    r = json.loads(resp)
    if code == 200:
        items = r.get("data") or []
        b64 = items[0].get("b64_json") if items else None
        info = check_image(b64, "t2i_think_top_extra_args") if b64 else None
        metrics = r.get("metrics") or {}
        record("t2i_think_pkg_json", http=code, elapsed_s=round(dt, 1), image=info,
               metrics=metrics if isinstance(metrics, dict) else None,
               response_keys=list(r.keys()))
    else:
        record("t2i_think_pkg_json", http=code, error=str(r)[:600], elapsed_s=round(dt, 1))
except Exception as e:
    record("t2i_think_pkg_json", http=code, parse_error=str(e), body_head=resp[:300].decode(errors="replace"))

# ---- 3: think via extra_params (canonical pass-through field) ----
t0 = time.time()
body = json.load(open(f"{PKG}/e2e/t2i_req_think.json"))
body.pop("extra_args", None)
body["extra_params"] = {"think": True}
code, resp = http("POST", "/v1/images/generations", json_body=body)
dt = time.time() - t0
try:
    r = json.loads(resp)
    if code == 200:
        items = r.get("data") or []
        b64 = items[0].get("b64_json") if items else None
        info = check_image(b64, "t2i_think_extra_params") if b64 else None
        metrics = r.get("metrics") or {}
        think_text = (metrics or {}).get("think_text", "")
        record("t2i_think_extra_params", http=code, elapsed_s=round(dt, 1), image=info,
               think_text=think_text[:500] if think_text else None,
               think_engaged=bool(think_text),
               metrics_keys=list(metrics.keys())[:10] if isinstance(metrics, dict) else None)
    else:
        record("t2i_think_extra_params", http=code, error=str(r)[:600], elapsed_s=round(dt, 1))
except Exception as e:
    record("t2i_think_extra_params", http=code, parse_error=str(e), body_head=resp[:300].decode(errors="replace"))


def edits_req(n_images: int, tag: str, size="1024x1024"):
    # /v1/images/edits 接收重复的 "image" 表单字段 (list[UploadFile])
    files = [("image", f"ref_{i:02d}.png", open(f"{IMG_DIR}/ref_{i:02d}.png", "rb").read(), "image/png")
             for i in range(n_images)]
    form = {
        "model": "sensenova-u1",
        "prompt": "Combine all reference subjects into one poster, keep every subject recognizable",
        "size": size,
        "num_inference_steps": "20",
        "n": "1",
    }
    t0 = time.time()
    code, resp = http("POST", "/v1/images/edits", form=form, files=files)
    dt = time.time() - t0
    try:
        r = json.loads(resp)
    except Exception:
        record(tag, http=code, non_json=resp[:300].decode(errors="replace"), elapsed_s=round(dt, 1))
        return
    if code == 200:
        items = r.get("data") or []
        b64 = items[0].get("b64_json") if items else None
        info = check_image(b64, f"{tag}_out") if b64 else None
        record(tag, http=code, elapsed_s=round(dt, 1), image=info)
    else:
        err = r.get("error") or r.get("detail") or r
        record(tag, http=code, error=str(err)[:600], elapsed_s=round(dt, 1))


# ---- 4: edits with 2 reference images (admission OK) ----
try:
    edits_req(2, "edits_2refs")
except Exception as e:
    record("edits_2refs", exception=str(e))

# ---- 5: edits with 65 reference images (expect admission rejection) ----
try:
    edits_req(65, "edits_65refs")
except Exception as e:
    record("edits_65refs", exception=str(e))

json.dump(results, open(f"{OUT}/e2e_results.json", "w"), indent=1, ensure_ascii=False)
print("E2E_DONE")
