import functools
import subprocess
import time


@functools.lru_cache(maxsize=1)
def _query_gpus(time_slot):
    try:
        rows = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,name,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ], text=True, timeout=4).splitlines()
    except (OSError, subprocess.SubprocessError):
        return []
    devices = []
    for row in rows:
        index, name, free, total = (value.strip() for value in row.split(","))
        devices.append(dict(id=int(index), name=name, free_mb=int(free), total_mb=int(total)))
    return devices


def gpu_info():
    return _query_gpus(int(time.monotonic() // 4))
