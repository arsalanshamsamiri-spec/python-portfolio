import sys, time, torch
B = int(sys.argv[1]); sh = (200, 300)
p = torch.randn(B, *sh, device="mps"); k = torch.randn(sh[0], sh[1] // 2 + 1, dtype=torch.complex64, device="mps") * 0.01
def chain(n):
    x = p
    for _ in range(n): x = torch.fft.irfft2(torch.fft.rfft2(x) * k, s=sh)
    return x
def chain_c(n):
    x = p.to(torch.complex64)
    for _ in range(n): x = torch.fft.ifft2(torch.fft.fft2(x) * 0.5)
    return x
def ew(n):
    x = p
    for _ in range(n): x = x * 0.5 + p
    return x
for name, f in [("rfft chain", chain), ("cfft chain", chain_c), ("elementwise", ew)]:
    f(5); torch.mps.synchronize(); t = time.time(); f(200); torch.mps.synchronize()
    print(name, B, (time.time() - t) / 200 * 1e3, "ms per item")
