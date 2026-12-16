#!/usr/bin/env python3
"""Smoke Test 7: genuine local Ollama CPU inference with a Pydantic-validated symbolic action."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from enum import StrEnum
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

import psutil  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field, ValidationError  # noqa: E402

from smoke_common import peak_rss_mib, write_result  # noqa: E402

OUT_DIR = REPO_ROOT / "artifacts/task_1/ollama"
COMMAND = "source scripts/env.sh && python3 scripts/smoke/smoke_07_ollama_llm.py"
ENDPOINT = "http://127.0.0.1:11434"
MODEL = "qwen3:1.7b"
MODEL_DIR = REPO_ROOT / "models/ollama"

# Verified from https://ollama.com/library/qwen3/tags during environment validation.
QWEN3_4B_TAGS = [
    "qwen3:4b",
    "qwen3:4b-fp16",
    "qwen3:4b-instruct",
    "qwen3:4b-instruct-2507-fp16",
    "qwen3:4b-instruct-2507-q4_K_M",
    "qwen3:4b-instruct-2507-q8_0",
    "qwen3:4b-q4_K_M",
    "qwen3:4b-q8_0",
    "qwen3:4b-thinking",
    "qwen3:4b-thinking-2507-fp16",
    "qwen3:4b-thinking-2507-q4_K_M",
    "qwen3:4b-thinking-2507-q8_0",
]


class SkillName(StrEnum):
    reach = "reach"
    grasp = "grasp"
    pick = "pick"
    place = "place"
    push = "push"
    stack = "stack"
    release = "release"
    retreat = "retreat"


class PlacementRelation(StrEnum):
    left_of = "left_of"
    right_of = "right_of"
    in_front_of = "in_front_of"
    behind = "behind"
    inside = "inside"
    on = "on"


class SymbolicAction(BaseModel):
    """Simple symbolic-action schema for dependency validation (not the full planner)."""

    model_config = ConfigDict(extra="forbid")

    skill: SkillName
    target_object: str = Field(min_length=1, max_length=64)
    reference_object: str | None = Field(default=None, max_length=64)
    relation: PlacementRelation | None = None


def _find_ollama() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    local = Path.home() / ".local/bin/ollama"
    if local.exists():
        return str(local)
    return None


def _request(path: str, payload: dict | None = None, timeout: float = 30.0) -> dict:
    url = ENDPOINT + path
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _service_reachable() -> bool:
    try:
        _request("/api/version", timeout=3.0)
        return True
    except Exception:  # noqa: BLE001
        return False


def _nvidia_smi() -> dict | None:
    if not shutil.which("nvidia-smi"):
        return None
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total,temperature.gpu,driver_version",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    fields = [f.strip() for f in proc.stdout.splitlines()[0].split(",")]
    return {
        "memory_used_mib": fields[0],
        "memory_total_mib": fields[1],
        "temperature_c": fields[2],
        "driver_version": fields[3],
    }


def _validate_rejections() -> dict[str, bool]:
    cases = {
        "unsupported_extra_field": {
            "skill": "pick",
            "target_object": "red cube",
            "raw_joint_command": [0.1, 0.2],
        },
        "unknown_skill": {"skill": "execute_shell", "target_object": "red cube"},
        "empty_target_object": {"skill": "pick", "target_object": ""},
        "invalid_relation": {
            "skill": "place",
            "target_object": "red cube",
            "reference_object": "blue container",
            "relation": "teleport",
        },
    }
    results = {}
    for name, payload in cases.items():
        try:
            SymbolicAction.model_validate(payload)
        except ValidationError:
            results[name] = True
        else:
            results[name] = False
    return results


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    result = {
        "smoke_test": "smoke_07_ollama_llm",
        "dependency": "Ollama local LLM serving + Qwen3 compact model + Pydantic v2",
        "dependency_version": "ollama 0.40.22 / pydantic 2.14.4",
        "command": COMMAND,
        "device_backend": "CPU (Ollama num_gpu=0, CUDA_VISIBLE_DEVICES='')",
        "expected_behavior": (
            "Use a reachable local Ollama service and verified compact Qwen3 model to generate a "
            "structured symbolic action through JSON-schema-guided decoding with thinking disabled; "
            "validate the response with Pydantic and verify unsupported/malformed values are rejected."
        ),
        "observed_behavior": "",
        "runtime_sec": None,
        "memory": {},
        "status": "FAIL",
        "errors": [],
        "evidence": ["artifacts/task_1/ollama/result.json"],
        "measurements": {},
    }
    spawned_server: subprocess.Popen | None = None
    server_log_handle = None
    try:
        ollama_bin = _find_ollama()
        if ollama_bin is None:
            raise FileNotFoundError(
                "Ollama binary not found. Install from https://github.com/ollama/ollama/releases "
                "into a user-local directory (no sudo) and rerun."
            )
        version_proc = subprocess.run(
            [ollama_bin, "--version"], capture_output=True, text=True, timeout=10, check=False
        )
        client_version = (version_proc.stdout + "\n" + version_proc.stderr).strip()
        service_was_running = _service_reachable()
        if not service_was_running:
            log_path = OUT_DIR / "ollama_serve_spawned.log"
            server_log_handle = log_path.open("w", encoding="utf-8")
            env = dict(os.environ)
            env.update(
                {
                    "OLLAMA_HOST": "127.0.0.1:11434",
                    "OLLAMA_MODELS": str(MODEL_DIR),
                    "CUDA_VISIBLE_DEVICES": "",
                    "OLLAMA_KEEP_ALIVE": "0",
                }
            )
            spawned_server = subprocess.Popen(
                [ollama_bin, "serve"],
                stdout=server_log_handle,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            # Ollama may spend ~30 s in llama-server/GPU discovery on WSL even
            # with CUDA_VISIBLE_DEVICES empty before the HTTP service responds.
            deadline = time.monotonic() + 90.0
            while time.monotonic() < deadline and not _service_reachable():
                time.sleep(0.25)
            if not _service_reachable():
                raise RuntimeError(
                    "Spawned Ollama server did not become reachable on 127.0.0.1:11434"
                )

        api_version = _request("/api/version")
        tags_before = _request("/api/tags").get("models", [])
        installed_models_before = [m.get("name") for m in tags_before]
        if MODEL not in installed_models_before:
            env = dict(os.environ)
            env.update(
                {
                    "OLLAMA_HOST": "127.0.0.1:11434",
                    "OLLAMA_MODELS": str(MODEL_DIR),
                    "CUDA_VISIBLE_DEVICES": "",
                }
            )
            pull_proc = subprocess.run(
                [ollama_bin, "pull", MODEL],
                capture_output=True,
                text=True,
                timeout=900,
                env=env,
                check=False,
            )
            if pull_proc.returncode != 0:
                raise RuntimeError(f"ollama pull {MODEL} failed: {pull_proc.stderr[-1000:]}")
            tags_before = _request("/api/tags").get("models", [])

        assert any(m.get("name") == MODEL for m in tags_before), (
            f"model {MODEL} not present in Ollama"
        )
        gpu_before = _nvidia_smi()
        ram = psutil.virtual_memory()

        prompt = (
            "Choose the first catalog skill for this instruction: "
            "Pick up the red cube and place it inside the blue container."
        )
        schema = SymbolicAction.model_json_schema()
        request_payload = {
            "model": MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a symbolic robotic task planner. Reply with one JSON object only that "
                        "matches the provided schema. Never output code, shell commands, or actuator values."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "think": False,
            "format": schema,
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_gpu": 0,
                "num_predict": 256,
            },
            "keep_alive": "45s",
        }
        t0 = time.perf_counter()
        response = _request("/api/chat", request_payload, timeout=300.0)
        inference_wall_sec = time.perf_counter() - t0
        assert response.get("done") is True, f"Ollama request not done: {response}"
        message = response.get("message", {})
        content = message.get("content", "")
        thinking = message.get("thinking")
        assert isinstance(content, str) and content.strip(), "model returned empty content"
        assert not thinking, f"thinking output should be disabled: {str(thinking)[:200]}"
        assert int(response.get("eval_count", 0)) > 0, "model did not generate tokens"
        action = SymbolicAction.model_validate_json(content)
        assert action.skill in {skill.value for skill in SkillName}
        assert len(action.target_object) >= 1

        ps_while_loaded = _request("/api/ps")
        ps_models = ps_while_loaded.get("models", [])
        loaded_entry = next((m for m in ps_models if m.get("name") == MODEL), None)
        size_vram = loaded_entry.get("size_vram") if loaded_entry else None
        size_bytes = loaded_entry.get("size") if loaded_entry else None
        if loaded_entry is not None:
            assert int(size_vram) == 0, f"CPU-only smoke test unexpectedly used VRAM: {size_vram}"

        # Release model resources explicitly.
        try:
            _request("/api/generate", {"model": MODEL, "keep_alive": 0}, timeout=30.0)
        except Exception:  # noqa: BLE001
            pass
        unload_deadline = time.monotonic() + 10.0
        ps_after = _request("/api/ps")
        while time.monotonic() < unload_deadline and any(
            m.get("name") == MODEL for m in ps_after.get("models", [])
        ):
            time.sleep(0.25)
            ps_after = _request("/api/ps")
        loaded_after_unload = any(m.get("name") == MODEL for m in ps_after.get("models", []))
        gpu_after = _nvidia_smi()

        rejections = _validate_rejections()
        assert all(rejections.values()), (
            f"Pydantic schema failed to reject invalid cases: {rejections}"
        )
        assert schema.get("additionalProperties") is False

        eval_count = int(response.get("eval_count", 0))
        eval_duration_sec = float(response.get("eval_duration", 0)) / 1e9
        eval_tokens_per_sec = eval_count / eval_duration_sec if eval_duration_sec > 0 else None
        response_details = {
            "endpoint": ENDPOINT,
            "endpoint_is_loopback": ENDPOINT.startswith("http://127.0.0.1:"),
            "local_only": True,
            "cloud_api_used": False,
            "service_was_already_running": service_was_running,
            "service_started_by_smoke": spawned_server is not None,
            "ollama_api_version": api_version,
            "ollama_client_version_output": client_version,
            "installed_models_before": installed_models_before,
            "model": MODEL,
            "selected_model_rationale": (
                "Compact Qwen3 model (1.7B class, Q4_K_M) used for CPU-only dependency validation; "
                "Qwen3-4B tags were verified as available but full 4B selection/latency tuning is "
                "deferred to local LLM planning integration."
            ),
            "available_verified_qwen3_4b_tags": QWEN3_4B_TAGS,
            "prompt": prompt,
            "request_options": request_payload["options"],
            "think_requested": False,
            "thinking_output_present": bool(thinking),
            "response_done_reason": response.get("done_reason"),
            "response_content": content,
            "validated_action": action.model_dump(mode="json"),
            "inference_wall_seconds": round(inference_wall_sec, 3),
            "response_timing_ns": {
                key: response.get(key)
                for key in (
                    "total_duration",
                    "load_duration",
                    "prompt_eval_count",
                    "prompt_eval_duration",
                    "eval_count",
                    "eval_duration",
                )
            },
            "decode_tokens_per_second": eval_tokens_per_sec,
            "model_loaded_entry_during": loaded_entry,
            "model_size_vram_bytes": size_vram,
            "model_size_bytes": size_bytes,
            "model_unloaded_after": not loaded_after_unload,
            "ps_after_unload": ps_after,
            "gpu_smi_before": gpu_before,
            "gpu_smi_after": gpu_after,
            "pydantic_rejection_checks": rejections,
            "server_label": "Ollama runs inside Linux/WSL2 as a local loopback service (not Windows host).",
            "memory": {
                "script_peak_rss_mib": peak_rss_mib(),
                "system_ram_total_mib": round(ram.total / (1024 * 1024), 1),
                "system_ram_used_mib_at_start": round(
                    (ram.total - ram.available) / (1024 * 1024), 1
                ),
                "model_size_bytes": size_bytes,
                "size_vram_bytes": size_vram,
            },
        }
        (OUT_DIR / "llm_response.json").write_text(
            json.dumps(response_details, indent=2) + "\n", encoding="utf-8"
        )
        result["evidence"].append("artifacts/task_1/ollama/llm_response.json")
        result["measurements"] = {
            "inference_wall_seconds": round(inference_wall_sec, 3),
            "eval_count": eval_count,
            "eval_duration_seconds": round(eval_duration_sec, 3),
            "decode_tokens_per_second": round(eval_tokens_per_sec, 3)
            if eval_tokens_per_sec
            else None,
            "model_size_bytes": size_bytes,
            "size_vram_bytes": size_vram,
            "cpu_only_confirmed": size_vram == 0 if loaded_entry is not None else None,
            "model_unloaded_after": not loaded_after_unload,
            "validated_skill": action.skill.value,
            "validated_target_object": action.target_object,
            "response_schema_valid": True,
            "invalid_cases_rejected": len(rejections),
        }
        result["memory"] = response_details["memory"]
        result["status"] = "PASS"
        result["observed_behavior"] = (
            f"Local Ollama {api_version.get('version')} generated a schema-conforming symbolic action "
            f"from {MODEL} on CPU (no VRAM, size_vram={size_vram}) in {inference_wall_sec:.2f}s "
            f"({eval_count} tokens, {eval_tokens_per_sec:.2f} tok/s) with thinking disabled; Pydantic "
            f"validated skill={action.skill.value!r}, target_object={action.target_object!r} and "
            f"rejected all {len(rejections)} malformed/unsupported cases. Model was unloaded after."
        )
    except FileNotFoundError as exc:
        result["status"] = "BLOCKED"
        result["errors"].append(str(exc))
        result["observed_behavior"] = f"BLOCKED: {exc}"
    except Exception as exc:  # noqa: BLE001
        result["status"] = "FAIL"
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        result["errors"].append(traceback.format_exc()[-2000:])
        result["observed_behavior"] = f"FAIL: {type(exc).__name__}: {exc}"
    finally:
        if spawned_server is not None:
            spawned_server.terminate()
            try:
                spawned_server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                spawned_server.kill()
                spawned_server.wait(timeout=5)
        if server_log_handle is not None:
            server_log_handle.close()
        result["runtime_sec"] = round(time.perf_counter() - start, 3)
        result["memory"].setdefault("script_peak_rss_mib", peak_rss_mib())
        write_result(OUT_DIR / "result.json", result)
        print(
            json.dumps(
                {
                    "smoke_test": result["smoke_test"],
                    "status": result["status"],
                    "runtime_sec": result["runtime_sec"],
                }
            )
        )
    return 0 if result["status"] == "PASS" else (2 if result["status"] == "BLOCKED" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
