#!/usr/bin/env python3
"""Write a Kubernetes Job that runs the NVML probe on one GPU node.

    python3 make_job.py --gpu H200 --num-gpu 2 [--phases all|v1|v2|...]
                        [--cpu N] [--memory SIZE] [--output FILE]
    bash ../../submit_job.sh FILE          # from pipeline/dev/nvml_probe

The probe, its load generator and the gpu_metrics package travel inside the
YAML as a base64 tarball, so the job needs no checkout and no new image. The
queue, PVC and GPU node label come from the site profile
(configs/sites/<site>.yaml). Results go to the develop PVC under
outputs/nvml_probe/<node>-<time>/, and the report is also printed to the
pod's log:

    kubectl -n <namespace> logs job/<job name>
"""

from __future__ import annotations

import argparse
import base64
import io
import shlex
import sys
import tarfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parents[1]
BUNDLE_FILES = ("probe.py", "load.py", "analyse.py")

SCRIPT = """\
set -u
OUT=/mnt/develop/outputs/nvml_probe/${{k8s_node_name}}-$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT" /dev/shm/nvml_probe
echo "Running on node $k8s_node_name; results in $OUT"
echo {bundle} | base64 -d | tar -xz -C /dev/shm/nvml_probe
python3 -c "import pynvml" 2>/dev/null \\
    || python3 -m pip install -q nvidia-ml-py \\
    || uv pip install --system -q nvidia-ml-py
nvidia-smi | tee "$OUT/nvidia-smi.txt"
cd /dev/shm/nvml_probe
python3 probe.py --out "$OUT" --backend {backend} --phases {phases} --phase-seconds {phase_seconds} \\
    --square-period {square_period} 2>&1 | tee "$OUT/probe.log"
echo "Results in $OUT"
"""


def bundle() -> str:
    """base64 of a .tar.gz holding gpu_metrics/ and the probe scripts."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        def add(path: Path, name: str):
            info = tar.gettarinfo(str(path), arcname=name)
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with open(path, "rb") as f:
                tar.addfile(info, f)

        for path in sorted((PIPELINE / "gpu_metrics").rglob("*.py")):
            if "__pycache__" not in path.parts:
                add(path, str(path.relative_to(PIPELINE)))
        for name in BUNDLE_FILES:
            add(HERE / name, name)
    return base64.b64encode(buf.getvalue()).decode()


def default_cpu(num_gpu: int) -> int:
    """One core per load process plus room for the probe and the sampler."""
    return 2 + 2 * num_gpu


def default_memory(num_gpu: int) -> str:
    """A torch process with CUDA loaded holds a few GB of host memory."""
    return f"{8 + 8 * num_gpu}Gi"


def make_job(site: dict, gpu: str, num_gpu: int, image: str,
             phase_seconds: float, square_period: float, phases: str = "all",
             cpu: int | None = None, memory: str | None = None,
             backend: str = "nvml") -> dict:
    script = SCRIPT.format(bundle=bundle(), phases=shlex.quote(phases),
                           backend=shlex.quote(backend),
                           phase_seconds=phase_seconds, square_period=square_period)
    metadata = {"generateName": f"nvml-probe-{gpu.lower()}x{num_gpu}-"}
    if site.get("queue"):
        metadata["labels"] = {"kueue.x-k8s.io/queue-name": site["queue"]}
    # Requests equal limits, so the probe is CPU-throttled if it needs more
    # than it asked for; probe.py records any throttling in its report.
    resources = {"cpu": cpu or default_cpu(num_gpu), "memory": memory or default_memory(num_gpu)}
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": metadata,
        "spec": {
            "completions": 1,
            "backoffLimit": 0,
            # Keep the pod a day, so its log (the report) can still be read.
            "ttlSecondsAfterFinished": 86400,
            "template": {"spec": {
                "restartPolicy": "Never",
                "containers": [{
                    "name": "nvml-probe",
                    "image": image,
                    "imagePullPolicy": "IfNotPresent",
                    "env": [{"name": "k8s_node_name",
                             "valueFrom": {"fieldRef": {"fieldPath": "spec.nodeName"}}}],
                    "command": ["/bin/bash", "-c"],
                    "args": [script],
                    "resources": {"requests": dict(resources),
                                  "limits": {**resources, "nvidia.com/gpu": num_gpu}},
                    "volumeMounts": [{"mountPath": "/mnt/develop", "name": "develop"},
                                     {"mountPath": "/dev/shm", "name": "dshm"}],
                }],
                "volumes": [
                    {"name": "develop",
                     "persistentVolumeClaim": {"claimName": site["pvcs"]["develop"]}},
                    {"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "4Gi"}},
                ],
                "nodeSelector": {"nvidia.com/gpu.product": site["gpu_products"][gpu]},
            }},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", default="H200", help="GPU name from the site profile's gpu_products")
    parser.add_argument("--num-gpu", type=int, default=2)
    parser.add_argument("--site", default="eidf")
    parser.add_argument("--image", default="vllm/vllm-openai:v0.16.0",
                        help="any image with python3, torch and CUDA (default: the MoE vLLM image)")
    parser.add_argument("--backend", default="nvml",
                        help="gpu_metrics backend the probe characterises (default: nvml)")
    parser.add_argument("--cpu", type=int,
                        help="CPU cores to request (default: 2 + 2 per GPU)")
    parser.add_argument("--memory",
                        help="memory to request, e.g. 16Gi (default: 8Gi + 8Gi per GPU)")
    parser.add_argument("--phases", default="all",
                        help="probe phases: all, v1, v2 or comma-separated names (see probe.py)")
    parser.add_argument("--phase-seconds", type=float, default=30.0)
    parser.add_argument("--square-period", type=float, default=1.0)
    parser.add_argument("--output", help="YAML file to write (default: nvml-probe-<gpu>x<n>.yaml here)")
    args = parser.parse_args()

    sys.path.insert(0, str(HERE))
    from probe import parse_phases
    try:
        parse_phases(args.phases)
    except ValueError as e:
        parser.error(str(e))
    site = yaml.safe_load((PIPELINE / "configs" / "sites" / f"{args.site}.yaml").read_text())
    if args.gpu not in site["gpu_products"]:
        parser.error(f"--gpu must be one of {sorted(site['gpu_products'])}")
    job = make_job(site, args.gpu, args.num_gpu, args.image,
                   args.phase_seconds, args.square_period, args.phases,
                   args.cpu, args.memory, args.backend)
    output = Path(args.output or HERE / f"nvml-probe-{args.gpu.lower()}x{args.num_gpu}.yaml")
    output.write_text(yaml.safe_dump(job, sort_keys=False, width=1 << 20))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
