import math

scores = [0.0] * 34 + [math.log(2.0)]
expected = [1 / 36] * 34 + [2 / 36]

def check_softmax_35(result):
    assert len(result) == 35
    assert all(math.isfinite(v) for v in result)
    assert abs(sum(result) - 1.0) < 1e-6
    assert all(abs(a - b) < 1e-6 for a, b in zip(result, expected))

largest = max(scores)
weights = [math.exp(score - largest) for score in scores]
denominator = sum(weights)
check_softmax_35([weight / denominator for weight in weights])
omitted_tail = expected[:32] + [0.0, 0.0, 0.0]
try:
    check_softmax_35(omitted_tail)
except AssertionError:
    pass  # 故意漏写尾部必须失败。
else:
    raise AssertionError("尾部漏写没有被检测到")

print("Softmax 35-column check passed; omitted tail was rejected.")
