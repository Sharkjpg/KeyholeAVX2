# The NVMe health log (log page 2) of a physical drive, through a handle opened with no
# access rights: temperature, and how often and how long the drive has throttled itself.
param([int]$Drive = 2)
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class Nvme {
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    public static extern IntPtr CreateFile(string name, uint access, uint share, IntPtr sec, uint disposition, uint flags, IntPtr template);
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern bool DeviceIoControl(IntPtr h, uint code, byte[] inBuf, int inSize, byte[] outBuf, int outSize, out int returned, IntPtr overlapped);
    [DllImport("kernel32.dll")]
    public static extern bool CloseHandle(IntPtr h);
    public static byte[] Health(int drive) {
        IntPtr h = CreateFile("\\\\.\\PhysicalDrive" + drive, 0, 3, IntPtr.Zero, 3, 0, IntPtr.Zero);
        if (h == new IntPtr(-1)) throw new Exception("open: error " + Marshal.GetLastWin32Error());
        byte[] q = new byte[8 + 40 + 512];
        BitConverter.GetBytes(50).CopyTo(q, 0);   // StorageDeviceProtocolSpecificProperty
        BitConverter.GetBytes(0).CopyTo(q, 4);    // PropertyStandardQuery
        BitConverter.GetBytes(3).CopyTo(q, 8);    // ProtocolTypeNvme
        BitConverter.GetBytes(2).CopyTo(q, 12);   // NVMeDataTypeLogPage
        BitConverter.GetBytes(2).CopyTo(q, 16);   // log page 2: SMART / health
        BitConverter.GetBytes(0).CopyTo(q, 20);
        BitConverter.GetBytes(40).CopyTo(q, 24);  // data after the 40-byte header
        BitConverter.GetBytes(512).CopyTo(q, 28);
        byte[] o = new byte[q.Length];
        int n;
        bool ok = DeviceIoControl(h, 0x002D1400, q, q.Length, o, o.Length, out n, IntPtr.Zero);
        int err = Marshal.GetLastWin32Error();
        CloseHandle(h);
        if (!ok) throw new Exception("query: error " + err);
        byte[] log = new byte[512];
        Array.Copy(o, 48, log, 0, 512);
        return log;
    }
}
'@
$log = [Nvme]::Health($Drive)
$u16 = { param($at) [BitConverter]::ToUInt16($log, $at) }
$u32 = { param($at) [BitConverter]::ToUInt32($log, $at) }
$u64 = { param($at) [BitConverter]::ToUInt64($log, $at) }
"{0}  composite {1} C, sensors {2}; critical warning 0x{3:x2}" -f (Get-Date -Format HH:mm:ss), ((& $u16 1) - 273), ((0..7 | ForEach-Object { & $u16 (200 + 2 * $_) } | Where-Object { $_ -gt 0 } | ForEach-Object { $_ - 273 }) -join ' '), $log[0]
"  above warning temperature {0} min, critical {1} min; throttle level 1: {2} times, {3} s; level 2: {4} times, {5} s" -f (& $u32 192), (& $u32 196), (& $u32 216), (& $u32 224), (& $u32 220), (& $u32 228)
"  read {0:N0} GB, written {1:N0} GB, busy {2} min, power-on {3} h, power cycles {4}" -f ((& $u64 32) * 512000 / 1e9), ((& $u64 48) * 512000 / 1e9), (& $u64 96), (& $u64 128), (& $u64 112)
