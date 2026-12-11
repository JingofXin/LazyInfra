import torch
import triton
import triton.language as tl


@triton.jit
def add_tiles(x, y, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < n
    a = tl.load(x + offsets, mask=valid, other=0.0)
    b = tl.load(y + offsets, mask=valid, other=0.0)
    tl.store(out + offsets, a + b, mask=valid)


n, block = 2050, 1024
x = torch.arange(n, device="cuda", dtype=torch.float32)
y = torch.ones_like(x)
out = torch.full_like(x, -1.0)
expected = x + y

add_tiles[(triton.cdiv(n, block),)](x, y, out, n, BLOCK=block)
assert torch.equal(out, expected)

out.fill_(-1.0)
add_tiles[(1,)](x, y, out, n, BLOCK=block)
assert torch.equal(out[:block], expected[:block])
assert torch.all(out[block:] == -1.0).item()

print("2050 results matched; a single program left the tail unwritten.")
