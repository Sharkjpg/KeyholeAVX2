# A file's extents on its volume (FSCTL_GET_RETRIEVAL_POINTERS), through a handle that can
# only read attributes: how many, and how large.
param([string[]]$Files)
Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
public static class Extents {
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    public static extern IntPtr CreateFile(string name, uint access, uint share, IntPtr sec, uint disposition, uint flags, IntPtr template);
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern bool DeviceIoControl(IntPtr h, uint code, byte[] inBuf, int inSize, byte[] outBuf, int outSize, out int returned, IntPtr overlapped);
    [DllImport("kernel32.dll")]
    public static extern bool CloseHandle(IntPtr h);
    // (clusters, first volume cluster) of each extent, in file order.
    public static List<long[]> Of(string path) {
        IntPtr h = CreateFile(path, 0x80, 7, IntPtr.Zero, 3, 0, IntPtr.Zero); // FILE_READ_ATTRIBUTES
        if (h == new IntPtr(-1)) throw new Exception("open: error " + Marshal.GetLastWin32Error());
        var all = new List<long[]>();
        long vcn = 0;
        byte[] o = new byte[1 << 16];
        while (true) {
            int n;
            bool ok = DeviceIoControl(h, 0x00090073, BitConverter.GetBytes(vcn), 8, o, o.Length, out n, IntPtr.Zero);
            int err = Marshal.GetLastWin32Error();
            if (!ok && err != 234) { CloseHandle(h); throw new Exception("query: error " + err); }
            int count = BitConverter.ToInt32(o, 0);
            long prev = BitConverter.ToInt64(o, 8);
            for (int i = 0; i < count; i++) {
                long next = BitConverter.ToInt64(o, 16 + 16 * i), lcn = BitConverter.ToInt64(o, 24 + 16 * i);
                all.Add(new long[] { next - prev, lcn });
                prev = next;
            }
            vcn = prev;
            if (ok) break;
        }
        CloseHandle(h);
        return all;
    }
}
'@
foreach ($f in $Files) {
    $e = [Extents]::Of($f)
    $mb = $e | ForEach-Object { $_[0] * 4096 / 1MB }
    $sorted = $mb | Sort-Object
    $i = Get-Item $f
    "{0}: {1:N1} GB in {2} extents; extent MB: smallest {3:N2}, median {4:N2}, largest {5:N0}; under 4.4 MB: {6}; created {7:yyyy-MM-dd HH:mm}, written {8:yyyy-MM-dd HH:mm}" -f $i.Name, ($i.Length / 1e9), $e.Count, $sorted[0], $sorted[[int]($sorted.Count / 2)], $sorted[-1], ($mb | Where-Object { $_ -lt 4.4 }).Count, $i.CreationTime, $i.LastWriteTime
}
