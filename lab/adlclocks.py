# Reads the reference PC's Radeon RX 7900 GRE's clocks, activity, power and temperatures from the
# driver's own library (atiadlxx.dll, installed with every AMD driver on Windows), one line every
# PERIOD seconds, until the file STOP exists or SECONDS pass; then prints a table by second. MARKS, if
# given, is a file of lines "WORD EPOCH-SECONDS" (written with `date +%s.%N` around an engine run):
# the second 0 is its "start" line. ADL_DUMP=1 prints every sensor the driver fills.
#   python -I lab/adlclocks.py OUT.csv SECONDS STOP PERIOD [MARKS]
# Read while the engine wrote the code reply (docs/benchmarks.md, "The reference PC"): the commands
# were this program in the background and `$E run` as the app starts UD-IQ4_XS, a rig job together.
import ctypes
import os
import statistics
import sys
import time

out, seconds, stop, period = sys.argv[1], float(sys.argv[2]), sys.argv[3], float(sys.argv[4])
marks = sys.argv[5] if len(sys.argv) > 5 else None

PATH = 256


class AdapterInfo(ctypes.Structure):
    _fields_ = [("iSize", ctypes.c_int), ("iAdapterIndex", ctypes.c_int), ("strUDID", ctypes.c_char * PATH),
                ("iBusNumber", ctypes.c_int), ("iDeviceNumber", ctypes.c_int), ("iFunctionNumber", ctypes.c_int),
                ("iVendorID", ctypes.c_int), ("strAdapterName", ctypes.c_char * PATH),
                ("strDisplayName", ctypes.c_char * PATH), ("iPresent", ctypes.c_int), ("iExist", ctypes.c_int),
                ("strDriverPath", ctypes.c_char * PATH), ("strDriverPathExt", ctypes.c_char * PATH),
                ("strPNPString", ctypes.c_char * PATH), ("iOSDisplayIndex", ctypes.c_int)]


class Sensor(ctypes.Structure):
    _fields_ = [("supported", ctypes.c_int), ("value", ctypes.c_int)]


class PMLog(ctypes.Structure):
    _fields_ = [("size", ctypes.c_int), ("sensors", Sensor * 256)]


# ADL_PMLOG_SENSORS: clocks in MHz, activity in percent, power in watts, temperatures in degrees C.
# Of these the 7900 GRE's driver fills all but 23 and 35; 73 is the board's power, 21 the GFX voltage in mV.
SENSORS = [("gfx_mhz", 1), ("mem_mhz", 2), ("gfx_busy", 19), ("mem_busy", 20), ("board_w", 73), ("power_w", 23),
           ("gfx_mv", 21), ("edge_c", 8), ("hotspot_c", 27), ("mem_c", 9), ("fan_rpm", 14), ("throttle", 35)]

libc = ctypes.cdll.msvcrt
libc.malloc.restype = ctypes.c_void_p
libc.malloc.argtypes = [ctypes.c_size_t]
MALLOC = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int)


@MALLOC
def alloc(size):
    return libc.malloc(size)


adl = ctypes.CDLL("atiadlxx.dll")
adl.ADL2_Main_Control_Create.argtypes = [MALLOC, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
adl.ADL2_Adapter_NumberOfAdapters_Get.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
adl.ADL2_Adapter_AdapterInfo_Get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
adl.ADL2_New_QueryPMLogData_Get.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(PMLog)]

context = ctypes.c_void_p()
if adl.ADL2_Main_Control_Create(alloc, 1, ctypes.byref(context)) != 0:
    sys.exit("ADL2_Main_Control_Create failed")
count = ctypes.c_int()
adl.ADL2_Adapter_NumberOfAdapters_Get(context, ctypes.byref(count))
infos = (AdapterInfo * count.value)()
adl.ADL2_Adapter_AdapterInfo_Get(context, ctypes.cast(infos, ctypes.c_void_p), ctypes.sizeof(infos))

log = PMLog()
index = None
for info in infos:
    if b"7900" in info.strAdapterName and adl.ADL2_New_QueryPMLogData_Get(context, info.iAdapterIndex,
                                                                           ctypes.byref(log)) == 0:
        index = info.iAdapterIndex
        print(f"adapter {index}: {info.strAdapterName.decode()}")
        break
if index is None:
    sys.exit("no RX 7900 adapter answered ADL2_New_QueryPMLogData_Get")
names = [name for name, i in SENSORS if log.sensors[i].supported]
print("sensors read:", ", ".join(names))
if os.environ.get("ADL_DUMP"):
    print("every sensor the driver fills:", " ".join(f"{i}={log.sensors[i].value}" for i in range(256)
                                                      if log.sensors[i].supported))

rows = []
end = time.time() + seconds
with open(out, "w") as f:
    f.write("time," + ",".join(names) + "\n")
    while time.time() < end and not os.path.exists(stop):
        now = time.time()
        if adl.ADL2_New_QueryPMLogData_Get(context, index, ctypes.byref(log)) == 0:
            values = {name: log.sensors[i].value for name, i in SENSORS if log.sensors[i].supported}
            rows.append((now, values))
            f.write(f"{now:.3f}," + ",".join(str(values[n]) for n in names) + "\n")
        time.sleep(max(0.0, period - (time.time() - now)))

start = rows[0][0] if rows else 0.0
if marks and os.path.exists(marks):
    for line in open(marks):
        word, value = line.split()
        if word == "start":
            start = float(value)
        print(f"{word} at {float(value) - start:+.1f} s")
print(f"{len(rows)} samples; by second from the engine's start, medians (throttle: every value seen)")
print("s     " + " ".join(f"{n:>9}" for n in names))
seconds_seen = sorted({int((t - start) // 1) for t, _ in rows})
for s in seconds_seen:
    group = [v for t, v in rows if int((t - start) // 1) == s]
    cells = []
    for n in names:
        if n == "throttle":
            cells.append(f"{'/'.join(str(x) for x in sorted({v[n] for v in group})):>9}")
        else:
            cells.append(f"{statistics.median(v[n] for v in group):>9.0f}")
    print(f"{s:+4d}  " + " ".join(cells))
