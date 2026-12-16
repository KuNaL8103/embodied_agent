#!/usr/bin/env bash
# Environment audit for embodied_agent (Task 1).
# Writes machine-readable results to artifacts/env_audit.json and a text
# summary to artifacts/task_1/env_audit_summary.txt.
# The audit is read-only with respect to the operating system and ROS install.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARTIFACTS_DIR="${REPO_ROOT}/artifacts"
TASK_DIR="${ARTIFACTS_DIR}/task_1"
mkdir -p "${TASK_DIR}"

export REPO_ROOT ARTIFACTS_DIR TASK_DIR

# Source ROS 2 Jazzy when present so rclpy/ros2 checks are meaningful.
if [ -f /opt/ros/jazzy/setup.bash ]; then
  # shellcheck disable=SC1091
  set +u
  source /opt/ros/jazzy/setup.bash
  set -u
fi

python3 - "${ARTIFACTS_DIR}/env_audit.json" "${TASK_DIR}/env_audit_summary.txt" <<'PY'
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import urllib.request
from pathlib import Path

out_json = Path(sys.argv[1])
out_txt = Path(sys.argv[2])


def run(cmd, timeout=10, env=None):
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
        return {
            "command": cmd if isinstance(cmd, str) else " ".join(cmd),
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except FileNotFoundError:
        return {"command": cmd, "returncode": 127, "stdout": "", "stderr": "not found"}
    except subprocess.TimeoutExpired:
        return {"command": cmd, "returncode": 124, "stdout": "", "stderr": "timeout"}


def first_line(text):
    return text.splitlines()[0].strip() if text else ""


def read_file(path, default=None):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return default


def redact_home(text):
    home = str(Path.home())
    if not text:
        return text
    return text.replace(home, "$HOME")


# ---------------------------------------------------------------- operating system
os_release = {}
for line in (read_file("/etc/os-release", "") or "").splitlines():
    if "=" in line:
        k, v = line.split("=", 1)
        os_release[k] = v.strip('"')

kernel = platform.release()
is_wsl = bool(os.environ.get("WSL_DISTRO_NAME")) or "microsoft" in kernel.lower() or Path("/proc/sys/fs/binfmt_misc/WSLInterop").exists()
wsl = {
    "is_wsl": bool(is_wsl),
    "wsl_distro_name": os.environ.get("WSL_DISTRO_NAME"),
    "wsl_interop": Path("/proc/sys/fs/binfmt_misc/WSLInterop").exists(),
    "wslinfo_networking_mode": run(["wslinfo", "--networking-mode"], timeout=5)["stdout"] or None,
}
# Inspect .wslconfig if present without exposing the Windows username.
wslconfig = {}
for candidate in Path("/mnt/c/Users").glob("*/.wslconfig") if Path("/mnt/c/Users").exists() else []:
    text = read_file(candidate, "") or ""
    for line in text.splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            if k.strip().lower() in {"memory", "processors", "swap", "localhostforwarding", "nestedvirtualization"}:
                wslconfig[f"windows_user_config:{k.strip()}"] = v.strip()
wsl["wslconfig_limits"] = wslconfig or None
wsl["meminfo_total_kb"] = None
for line in (read_file("/proc/meminfo", "") or "").splitlines():
    if line.startswith("MemTotal:"):
        wsl["meminfo_total_kb"] = int(line.split()[1])

operating_system = {
    "pretty_name": os_release.get("PRETTY_NAME"),
    "id": os_release.get("ID"),
    "version_id": os_release.get("VERSION_ID"),
    "kernel": kernel,
    "architecture": platform.machine(),
    "native_linux": not bool(is_wsl),
    "wsl": wsl,
}

# ---------------------------------------------------------------- hardware
lscpu = run(["lscpu"]).get("stdout", "")
cpu_info = {}
for line in lscpu.splitlines():
    if ":" in line:
        k, v = line.split(":", 1)
        cpu_info[k.strip()] = v.strip()
logical = int(cpu_info.get("CPU(s)", "0") or 0)
threads_per_core = int(cpu_info.get("Thread(s) per core", "1") or 1)
physical = logical // threads_per_core if logical and threads_per_core else None

meminfo = {}
for line in (read_file("/proc/meminfo", "") or "").splitlines():
    if ":" in line:
        k, v = line.split(":", 1)
        parts = v.strip().split()
        if parts and parts[0].isdigit():
            meminfo[k] = int(parts[0])

disk = shutil.disk_usage(os.environ.get("HOME", "/"))
gpu = {"available": False}
smi = run(
    [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.used,memory.free,driver_version,temperature.gpu,utilization.gpu",
        "--format=csv,noheader,nounits",
    ],
    timeout=10,
)
if smi["returncode"] == 0 and smi["stdout"]:
    fields = [f.strip() for f in smi["stdout"].splitlines()[0].split(",")]
    if len(fields) >= 7:
        gpu = {
            "available": True,
            "name": fields[0],
            "memory_total_mib": fields[1],
            "memory_used_mib": fields[2],
            "memory_free_mib": fields[3],
            "driver_version": fields[4],
            "temperature_c": fields[5],
            "utilization_percent": fields[6],
        }
smi_full = run(["nvidia-smi"], timeout=10).get("stdout", "")
m = re.search(r"CUDA Version:\s*([0-9.]+)", smi_full)
gpu["cuda_umd_version"] = m.group(1) if m else None
gpu["nvcc"] = shutil.which("nvcc")
gpu["wsl_dri_devices"] = sorted(str(p) for p in Path("/dev/dri").glob("*")) if Path("/dev/dri").exists() else []

thermal = {
    "thermal_zones": [],
    "cpu_temperature_available": False,
}
for zone_type in sorted(Path("/sys/class/thermal").glob("thermal_zone*/type")):
    t = read_file(zone_type)
    if t:
        thermal["thermal_zones"].append(t)
sensors = shutil.which("sensors")
thermal["lm_sensors_binary"] = sensors
if sensors:
    sensor_out = run(["sensors"], timeout=5).get("stdout", "")
    thermal["sensors_readable"] = bool(re.search(r"[0-9]+\.[0-9]+°C", sensor_out))
else:
    thermal["sensors_readable"] = False
thermal["cpu_temperature_available"] = thermal["sensors_readable"] or bool(thermal["thermal_zones"])
thermal["gpu_temperature_available"] = gpu.get("temperature_c") not in (None, "", "[N/A]", "N/A")

hardware = {
    "cpu_model": cpu_info.get("Model name"),
    "logical_cpus": logical or None,
    "physical_cpus": physical,
    "threads_per_core": threads_per_core,
    "ram_total_mib": round(meminfo.get("MemTotal", 0) / 1024, 1) if meminfo else None,
    "ram_available_mib": round(meminfo.get("MemAvailable", 0) / 1024, 1) if meminfo else None,
    "swap_total_mib": round(meminfo.get("SwapTotal", 0) / 1024, 1) if meminfo else None,
    "swap_free_mib": round(meminfo.get("SwapFree", 0) / 1024, 1) if meminfo else None,
    "disk_total_gib": round(disk.total / 1024**3, 1),
    "disk_free_gib": round(disk.free / 1024**3, 1),
    "gpu": gpu,
}

# ---------------------------------------------------------------- software
py_version = run(["/usr/bin/python3", "--version"])
pip_version = run(["/usr/bin/python3", "-m", "pip", "--version"])
venv_check = run(["/usr/bin/python3", "-c", "import venv; print('venv-ok')"])
ensurepip_check = run(["/usr/bin/python3", "-c", "import ensurepip; print('ensurepip-ok')"])

ros_checks = {
    "ros_distro_env": os.environ.get("ROS_DISTRO"),
    "ros_jazzy_prefix": Path("/opt/ros/jazzy").is_dir(),
    "setup_bash_present": Path("/opt/ros/jazzy/setup.bash").is_file(),
    "ros2_binary": shutil.which("ros2"),
}
# Probe rclpy in the system Python with ROS sourced.
rclpy_probe = run(
    ["/usr/bin/python3", "-c", "import rclpy, rclpy.node; print('rclpy-ok')"],
    timeout=20,
)
ros_checks["rclpy_importable"] = rclpy_probe["returncode"] == 0 and "rclpy-ok" in rclpy_probe["stdout"]
ros_checks["rclpy_probe_stderr"] = rclpy_probe["stderr"][:500] if rclpy_probe["stderr"] else None
ros_checks["colcon_binary"] = shutil.which("colcon")
ros_checks["rosdep_binary"] = shutil.which("rosdep")
ros_checks["colcon_version"] = first_line(run(["colcon", "version"]).get("stdout", ""))
ros_checks["rosdep_version"] = first_line(run(["rosdep", "--version"]).get("stdout", ""))

software = {
    "system_python": first_line(py_version["stdout"]),
    "python_binary": "/usr/bin/python3",
    "pip": first_line(pip_version["stdout"]),
    "venv_support": venv_check["returncode"] == 0,
    "ensurepip_available": ensurepip_check["returncode"] == 0,
    "ros2": ros_checks,
    "git_version": first_line(run(["git", "--version"]).get("stdout", "")),
    "gh_version": first_line(run(["gh", "--version"]).get("stdout", "")),
    "gh_auth": None,
    "cmake_version": first_line(run(["cmake", "--version"]).get("stdout", "")),
    "cxx_compiler": first_line(run(["g++", "--version"]).get("stdout", "")),
    "docker_binary": shutil.which("docker"),
}

gh_auth = run(["gh", "auth", "status"], timeout=10)
# Keep only non-secret status lines (never token values).
gh_lines = []
for line in (gh_auth["stdout"] + "\n" + gh_auth["stderr"]).splitlines():
    if "Token:" in line or "token" in line.lower():
        continue
    gh_lines.append(line.strip())
software["gh_auth"] = {
    "returncode": gh_auth["returncode"],
    "authenticated": gh_auth["returncode"] == 0,
    "status_summary": [ln for ln in gh_lines if ln][:6],
}

# Relevant Python packages visible to the system interpreter (with ROS sourced).
pkg_probe = r'''
import importlib, json
mods = ["numpy","scipy","cv2","torch","transformers","mujoco","pydantic","pytest","rclpy","rclpy.node","sensor_msgs","geometry_msgs","yaml","pandas","matplotlib","ruff","py_trees","py_trees_ros","mink","mink.lie","ompl","toppra","ruckig","open3d","groundingdino","sam2"]
out = {}
for m in mods:
    try:
        mod = importlib.import_module(m)
        out[m] = {"available": True, "version": str(getattr(mod, "__version__", getattr(mod, "VERSION", "unknown"))), "file": getattr(mod, "__file__", None)}
    except Exception as e:
        out[m] = {"available": False, "error": f"{type(e).__name__}: {e}"[:300]}
print(json.dumps(out))
'''
probe = run(["/usr/bin/python3", "-c", pkg_probe], timeout=60)
try:
    packages = json.loads(probe["stdout"].splitlines()[-1]) if probe["stdout"] else {}
except Exception:
    packages = {"probe_error": probe["stderr"][:500]}

apt_numpy = run(["dpkg-query", "-W", "-f=${Version}", "python3-numpy"])
numpy_path = packages.get("numpy", {}).get("file")
numpy_version = packages.get("numpy", {}).get("version")
numpy_abi = {
    "imported_version": numpy_version,
    "imported_from_user_or_local_site": bool(numpy_path and (".local" in numpy_path or "dist-packages" not in numpy_path)),
    "apt_python3_numpy_version": apt_numpy["stdout"] if apt_numpy["returncode"] == 0 else None,
    "rclpy_import_with_numpy": run(["/usr/bin/python3", "-c", "import rclpy, numpy; print('ok')"], timeout=20)["returncode"] == 0,
}
software["python_packages"] = packages
software["numpy_abi"] = numpy_abi

# ---------------------------------------------------------------- graphics
graphics = {
    "display": os.environ.get("DISPLAY"),
    "wayland_display": os.environ.get("WAYLAND_DISPLAY"),
    "wslg_path_present": Path("/mnt/wslg").exists(),
    "x11_socket_present": Path("/tmp/.X11-unix/X0").exists() or bool(os.environ.get("DISPLAY")),
    "libegl_present": any(Path(p).exists() for p in ["/usr/lib/x86_64-linux-gnu/libEGL.so.1", "/usr/lib/x86_64-linux-gnu/libEGL.so"]),
    "libosmesa_present": any(Path("/usr/lib/x86_64-linux-gnu").glob("libOSMesa.so*")),
    "libgl_present": any(Path("/usr/lib/x86_64-linux-gnu").glob("libGL.so*")),
}
if shutil.which("glxinfo"):
    glx = run(["glxinfo", "-B"], timeout=10)
    graphics["glxinfo_available"] = glx["returncode"] == 0
    if glx["returncode"] == 0:
        keep = [ln for ln in glx["stdout"].splitlines() if any(k in ln for k in ["OpenGL renderer", "OpenGL version", "direct rendering", "Error"])]
        graphics["glxinfo_summary"] = keep[:5]
else:
    graphics["glxinfo_available"] = False
graphics["mesa_devices"] = [str(p) for p in sorted(Path("/dev/dri").glob("*"))] if Path("/dev/dri").exists() else []

# ---------------------------------------------------------------- local inference (Ollama)
ollama = {
    "binary": shutil.which("ollama") or (str(Path.home() / ".local/bin/ollama") if (Path.home() / ".local/bin/ollama").exists() else None),
    "version": None,
    "service_reachable": False,
    "endpoint": "http://127.0.0.1:11434",
    "installed_models": [],
    "running_models": [],
    "in_wsl_or_linux": None,
    "host_windows_service": False,
    "gpu_acceleration_observed": None,
}
ollama_bin = ollama["binary"]
if ollama_bin:
    v = run([ollama_bin, "--version"], timeout=10)
    ollama["version"] = first_line(v["stdout"] or v["stderr"]) or None
try:
    with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=3) as resp:
        tags = json.loads(resp.read().decode("utf-8"))
    ollama["service_reachable"] = True
    ollama["installed_models"] = [
        {
            "name": m.get("name"),
            "size_bytes": m.get("size"),
            "modified_at": m.get("modified_at"),
            "details": m.get("details"),
        }
        for m in tags.get("models", [])
    ]
    with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=3) as resp:
        ps = json.loads(resp.read().decode("utf-8"))
    ollama["running_models"] = ps.get("models", [])
except Exception as exc:
    ollama["service_error"] = f"{type(exc).__name__}: {exc}"[:200]
if ollama["service_reachable"]:
    # Uptime/user info is deliberately not collected; reachable loopback endpoint in WSL2
    # is reported as running in the Linux/WSL environment unless a Windows service owns it.
    ps_out = run(["ps", "-eo", "comm,args"], timeout=5)["stdout"]
    ollama["in_wsl_or_linux"] = "ollama" in ps_out
    ollama["gpu_acceleration_observed"] = None

# ---------------------------------------------------------------- project virtual environment
repo_root = Path(os.environ.get("REPO_ROOT", "."))
venv_dir = repo_root / ".venv"
project_venv = {"present": False}
venv_probe_py = r'''
import json, sys
from importlib import metadata
from pathlib import Path
names = ["numpy","scipy","PyYAML","mujoco","mink","ompl","toppra","ruckig","pydantic","py-trees","open3d-cpu","torch","torchvision","transformers","opencv-python-headless","pillow","pandas","matplotlib","psutil","pytest","ruff"]
versions = {}
for name in names:
    try:
        versions[name] = metadata.version(name)
    except Exception:
        versions[name] = None
try:
    import numpy
    numpy_info = {"version": numpy.__version__, "file": numpy.__file__}
except Exception as exc:
    numpy_info = {"error": str(exc)}
print(json.dumps({"prefix": sys.prefix, "base_prefix": sys.base_prefix, "executable": sys.executable, "versions": versions, "numpy": numpy_info}))
'''
if (venv_dir / "bin/python").exists():
    env_probe = dict(os.environ)
    env_probe["PYTHONNOUSERSITE"] = "1"
    vp = subprocess.run([str(venv_dir / "bin/python"), "-c", venv_probe_py], capture_output=True, text=True, timeout=60, env=env_probe, check=False)
    project_venv = {
        "present": True,
        "python": first_line(run([str(venv_dir / "bin/python"), "--version"], timeout=10).get("stdout", "")),
        "pyvenv_cfg_include_system_site_packages": "include-system-site-packages = true" in (read_file(venv_dir / "pyvenv.cfg", "") or ""),
        "probe_returncode": vp.returncode,
    }
    if vp.returncode == 0 and vp.stdout.strip():
        try:
            info = json.loads(vp.stdout.strip().splitlines()[-1])
            info["prefix"] = "$REPO/.venv" if info.get("prefix", "").startswith(str(repo_root)) else info.get("prefix")
            info["executable"] = "$REPO/.venv/bin/python"
            if info.get("numpy", {}).get("file"):
                info["numpy"]["file"] = redact_home(str(info["numpy"]["file"])).replace(str(repo_root), "$REPO")
            project_venv["probe"] = info
        except Exception as exc:
            project_venv["probe_error"] = str(exc)
    else:
        project_venv["probe_stderr"] = vp.stderr[:500]
software["project_venv"] = project_venv

# ---------------------------------------------------------------- assemble
audit = {
    "schema_version": 1,
    "generated_by": "scripts/audit_env.sh",
    "hostname_redacted": True,
    "operating_system": operating_system,
    "hardware": hardware,
    "thermal": thermal,
    "software": software,
    "graphics": graphics,
    "local_inference": ollama,
}
out_json.write_text(json.dumps(audit, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def yn(v):
    return "yes" if v else "no"


lines = [
    "embodied_agent environment audit (sanitized summary)",
    f"OS: {operating_system['pretty_name']} ({operating_system['kernel']}, {operating_system['architecture']})",
    f"WSL2: {yn(wsl['is_wsl'])}" + (f" (distro: {wsl['wsl_distro_name']})" if wsl.get("wsl_distro_name") else ""),
    f"CPU: {hardware['cpu_model']} | logical={hardware['logical_cpus']} physical={hardware['physical_cpus']}",
    f"RAM: total={hardware['ram_total_mib']} MiB available={hardware['ram_available_mib']} MiB swap={hardware['swap_total_mib']} MiB",
    f"Disk: total={hardware['disk_total_gib']} GiB free={hardware['disk_free_gib']} GiB",
    f"GPU: {gpu.get('name', 'none')} | VRAM={gpu.get('memory_total_mib', 'n/a')} MiB used={gpu.get('memory_used_mib', 'n/a')} MiB driver={gpu.get('driver_version')} CUDA_UMD={gpu.get('cuda_umd_version')} temp={gpu.get('temperature_c')} C",
    f"Python: {software['system_python']} | pip: {software['pip']} | venv module: {yn(software['venv_support'])} | ensurepip: {yn(software['ensurepip_available'])}",
    f"ROS: {ros_checks['ros_distro_env'] or 'not sourced'} | /opt/ros/jazzy={yn(ros_checks['ros_jazzy_prefix'])} | rclpy={yn(ros_checks['rclpy_importable'])} | colcon={ros_checks['colcon_binary']} | rosdep={ros_checks['rosdep_binary']}",
    f"NumPy: {numpy_version} ({redact_home(numpy_path)}) | apt python3-numpy={numpy_abi['apt_python3_numpy_version']} | rclpy+numpy={yn(numpy_abi['rclpy_import_with_numpy'])}",
    f"Graphics: DISPLAY={graphics['display']} WAYLAND_DISPLAY={graphics['wayland_display']} | WSLg={yn(graphics['wslg_path_present'])} | EGL={yn(graphics['libegl_present'])} OSMesa={yn(graphics['libosmesa_present'])} GL={yn(graphics['libgl_present'])}",
    f"Ollama: binary={redact_home(ollama['binary'])} version={ollama['version']} service={yn(ollama['service_reachable'])} models={[m['name'] for m in ollama['installed_models']]}",
    f"Project venv: present={yn(project_venv.get('present', False))} include-system-site-packages={yn(project_venv.get('pyvenv_cfg_include_system_site_packages', False))}",
    f"Thermal: CPU telemetry={yn(thermal['cpu_temperature_available'])} GPU telemetry={yn(thermal['gpu_temperature_available'])}",
]
summary = "\n".join(lines) + "\n"
out_txt.write_text(summary, encoding="utf-8")
print(summary, end="")
PY

echo "Environment audit written to ${ARTIFACTS_DIR}/env_audit.json"
