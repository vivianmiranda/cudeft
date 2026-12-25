"""Example: 1-loop, quadratic, and 2-loop matter power spectrum for a power-law P_L(k)."""

import numpy as np
import cudeft

size = 100
step_size = (np.log(1e4) - np.log(1e-5)) / size
logk = np.log(1e-5) + np.arange(size, dtype=np.float64) * step_size
logp = -2.2 * logk

logk_eval = np.log(np.array([0.01, 0.1, 1.0, 10.0], dtype=np.float64))

result_mm1 = cudeft.p_mm(logk_eval, len(logk_eval), logp, logk, size, 50.0, "1")
result_mmq = cudeft.p_mm(logk_eval, len(logk_eval), logp, logk, size, 50.0, "quad")
result_mm2 = cudeft.p_mm(logk_eval, len(logk_eval), logp, logk, size, 50.0, "2", epsrel=1e-2, epsabs=1e-3, epsabs_scale=False)

print(f"cudeft (has_gpu={cudeft.has_gpu()}) RESULT =")
for i in range(len(logk_eval)):
    print(
        "{:2e}, {:3e}, {:3e}, {:3e}".format(
            np.exp(logk_eval[i]),
            result_mm1[i],
            result_mmq[i],
            result_mm2[i],
        )
    )
