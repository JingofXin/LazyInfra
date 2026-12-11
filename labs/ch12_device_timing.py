import statistics
import torch

x = torch.randn(1024, 4096, device="cuda", dtype=torch.bfloat16)
w = torch.ones(4096, device="cuda", dtype=x.dtype)
eps = 1e-6

def reference():
    z = x.float()
    return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)
            * w.float()).to(x.dtype)

def candidate():
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), w, eps)

# 算术演示阈值；真实候选应按目标 dtype 与训练敏感性校准。
torch.testing.assert_close(candidate(), reference(), atol=2e-2, rtol=2e-2)
for _ in range(20):
    reference()
    candidate()
torch.cuda.synchronize()
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

def window(op, repeats=20):
    start.record()
    for _ in range(repeats):
        op()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repeats

def paired(a, b, windows=30):
    a_samples, b_samples, differences = [], [], []
    for i in range(windows):
        if i % 2:
            tb, ta = window(b), window(a)
        else:
            ta, tb = window(a), window(b)
        a_samples.append(ta)
        b_samples.append(tb)
        differences.append(tb - ta)
    return a_samples, b_samples, differences

def report(label, samples):
    a_samples, b_samples, differences = samples
    a_med, b_med = statistics.median(a_samples), statistics.median(b_samples)
    print(label, "A median ms", a_med, "B median ms", b_med,
          "A/B ratio", a_med / b_med,
          "B-A median ms", statistics.median(differences),
          "B-A range ms", (min(differences), max(differences)))

report("A/A noise", paired(reference, reference))
report("B-A", paired(reference, candidate))
report("A/A drift", paired(reference, reference))
