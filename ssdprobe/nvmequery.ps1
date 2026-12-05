# NVMe identify data and features of a physical drive, through a handle opened with no access
# rights: power states, the power state now, autonomous power state transitions, the host memory buffer.
param([int]$Drive = 2)
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class NvmeQ {
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    public static extern IntPtr CreateFile(string name, uint access, uint share, IntPtr sec, uint disposition, uint flags, IntPtr template);
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern bool DeviceIoControl(IntPtr h, uint code, byte[] inBuf, int inSize, byte[] outBuf, int outSize, out int returned, IntPtr overlapped);
    [DllImport("kernel32.dll")]
    public static extern bool CloseHandle(IntPtr h);
    // Returns the descriptor's 40-byte header followed by `len` bytes of data; FixedProtocolReturnData is at byte 24 of the header.
    public static byte[] Query(int drive, int dataType, int value, int sub, int len) {
        IntPtr h = CreateFile("\\\\.\\PhysicalDrive" + drive, 0, 3, IntPtr.Zero, 3, 0, IntPtr.Zero);
        if (h == new IntPtr(-1)) throw new Exception("open: error " + Marshal.GetLastWin32Error());
        byte[] q = new byte[8 + 40 + len];
        BitConverter.GetBytes(50).CopyTo(q, 0);
        BitConverter.GetBytes(0).CopyTo(q, 4);
        BitConverter.GetBytes(3).CopyTo(q, 8);
        BitConverter.GetBytes(dataType).CopyTo(q, 12);
        BitConverter.GetBytes(value).CopyTo(q, 16);
        BitConverter.GetBytes(sub).CopyTo(q, 20);
        BitConverter.GetBytes(len > 0 ? 40 : 0).CopyTo(q, 24);
        BitConverter.GetBytes(len).CopyTo(q, 28);
        byte[] o = new byte[q.Length];
        int n;
        bool ok = DeviceIoControl(h, 0x002D1400, q, q.Length, o, o.Length, out n, IntPtr.Zero);
        int err = Marshal.GetLastWin32Error();
        CloseHandle(h);
        if (!ok) throw new Exception("query " + dataType + "/" + value + ": error " + err);
        byte[] r = new byte[o.Length - 8];
        Array.Copy(o, 8, r, 0, r.Length);
        return r;
    }
}
'@
$id = [NvmeQ]::Query($Drive, 1, 1, 0, 4096)   # identify controller
$d = { param($at) [BitConverter]::ToUInt32($id, 40 + $at) }
$model = [Text.Encoding]::ASCII.GetString($id, 40 + 24, 40).Trim()
$fw = [Text.Encoding]::ASCII.GetString($id, 40 + 64, 8).Trim()
$npss = $id[40 + 263]
"model '$model', firmware '$fw'; APSTA (autonomous power states supported) $($id[40 + 265] -band 1); HMB preferred $((& $d 272) * 4 / 1024) MiB, minimum $((& $d 276) * 4 / 1024) MiB"
for ($p = 0; $p -le $npss; $p++) {
    $at = 40 + 2048 + 32 * $p
    $mp = [BitConverter]::ToUInt16($id, $at); $flags = $id[$at + 3]
    $scale = if ($flags -band 1) { 0.0001 } else { 0.01 }
    "  PS$p max {0:N2} W{1}, entry {2} us, exit {3} us, relative read throughput {4}, read latency {5}" -f ($mp * $scale), $(if ($flags -band 2) { ' (non-operational)' } else { '' }), [BitConverter]::ToUInt32($id, $at + 4), [BitConverter]::ToUInt32($id, $at + 8), ($id[$at + 12] -band 31), ($id[$at + 13] -band 31)
}
foreach ($f in @(@(2, 'power management'), @(0x0C, 'autonomous power state transitions'), @(0x0D, 'host memory buffer'), @(0x10, 'host controlled thermal management'))) {
    try {
        $r = [NvmeQ]::Query($Drive, 3, $f[0], 0, 0)   # get features, current value
        "feature 0x{0:x2} {1}: dword0 = 0x{2:x8}" -f $f[0], $f[1], [BitConverter]::ToUInt32($r, 24)
    } catch { "feature 0x{0:x2} {1}: {2}" -f $f[0], $f[1], $_.Exception.Message }
}
