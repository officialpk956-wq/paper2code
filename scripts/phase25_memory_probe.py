"""Windows process RSS measurements for a bounded local Redis admission workload."""
import ctypes
from ctypes import wintypes
import json, time, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from redis import Redis
from backend.services import sandbox_admission as admission

class Counters(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]

def memory():
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    counters = Counters(); counters.cb = ctypes.sizeof(counters)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return {'rss_mib':round(counters.WorkingSetSize/1048576,2),'peak_rss_mib':round(counters.PeakWorkingSetSize/1048576,2)}

def main():
    admission.KEY = 'p2c:memory:' + uuid4().hex
    client = Redis.from_url('redis://127.0.0.1:6387/15', socket_timeout=2, socket_connect_timeout=2)
    limiter = admission.SandboxAdmission(8, client=client, distributed=True)
    def work(i):
        with limiter.slot():
            time.sleep(.001)
    try:
        client.ping(); baseline = memory(); samples=[]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for batch in range(10):
                list(pool.map(work, range(200)))
                assert client.zcard(admission.KEY)==0
                samples.append(memory())
        print(json.dumps({'status':'passed','operations':2000,'baseline':baseline,'samples':samples},indent=2))
    finally:
        client.delete(admission.KEY); client.close()

if __name__=='__main__': main()
