import sys, torch, numpy as np
sys.path.insert(0, "fwi")
import solver2
S = solver2.Solver(160, 256, "cpu")
q1 = torch.randn(1, S.NX, S.NY); q2 = torch.randn(1, S.NX, S.NY)
W = torch.fft.fft2(torch.complex(q1, q2))
ab = torch.fft.ifft2(S.na * W + S.nb * S.negk(W).conj())
r1 = torch.fft.ifft2((S.na + S.nb) * torch.fft.fft2(q1.to(torch.complex64)))
r2 = torch.fft.ifft2((S.na - S.nb) * torch.fft.fft2(q2.to(torch.complex64)))
print((ab.real - r1.real).abs().max(), (ab.imag - r2.real).abs().max(), r1.imag.abs().max(), r1.real.abs().max())
print(S.na.abs().max(), S.nb.abs().max())
