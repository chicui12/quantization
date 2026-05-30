from synthetic_experiments import make_synthetic_design, sample_weight
from config_and_utils import QuantConfig
from quantization import quantize_vector

X = make_synthetic_design(m=64, n=16, rank=4, spectrum_kind="flat", spectrum_param=1.0, seed=0)
w = sample_weight(n=16, seed=1)
cfg = QuantConfig(bits=2, seed=0)

wq, q, G = quantize_vector(w, X, method="optimized_g", cfg=cfg)
print(wq.shape, q.shape, G.shape)
print("diag(G):", G.diagonal()[:5])