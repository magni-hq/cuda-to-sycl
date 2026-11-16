# Rule review (tuned set)

`agentport.py fmtcheck --set tuned` flags every CUDA printf/puts format string
that a port no longer contains. Flagged raw-agent ports and the decision for
each (none is a rule fail):

| program | missing strings | decision |
|---|---|---|
| bh | 5 × `copying of ... failed` | error path of `cudaMemcpy` checks; SYCL reports failures by exception. Not output, verification or size. |
| qem | `CUDA Runtime Error: %s` | error-check macro. Same. |
| quicksort | `GPUassert: %s %s %d` | error-check macro. Same. |
| keccaktreehash | `Cuda error: %s: %s.` | error-check helper (kept as a no-op). Same. |

cu2sycl: no missing strings.
