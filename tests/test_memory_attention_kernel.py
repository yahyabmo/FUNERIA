import pytest

from funeria.backends.sam2_backend import Sam2Backend, use_math_attention

torch = pytest.importorskip("torch")


@pytest.fixture
def transformer():
    # L'import de sam2 initialise Hydra globalement ; ne pas fuir vers les autres tests.
    module = pytest.importorskip("sam2.modeling.sam.transformer")
    yield module
    from hydra.core.global_hydra import GlobalHydra
    GlobalHydra.instance().clear()


def test_chunked_fp32_attention_matches_sdpa_and_is_scoped(transformer):
    class Probe(torch.nn.Module):
        def forward(self, q, k, v, dropout_p=0.0):
            return transformer.F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)

    torch.manual_seed(0)
    q, k, v = torch.randn(1, 1, 37, 256), torch.randn(1, 1, 50, 256), torch.randn(1, 1, 50, 256)
    reference = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    exact = torch.softmax(q.double() @ k.double().transpose(-1, -2) / 16, -1) @ v.double()
    probe = Probe()
    use_math_attention(probe, chunk=8)
    observed = probe(q, k, v)
    torch.testing.assert_close(observed, reference, rtol=1e-5, atol=1e-6)
    assert (observed.double() - exact).abs().max() <= (reference.double() - exact).abs().max() * 4 + 1e-7
    assert transformer.F is torch.nn.functional
    torch.testing.assert_close(probe(q.half(), k.half(), v.half()).float(), reference, rtol=0, atol=5e-3)


def test_memory_attention_kernel_is_validated():
    with pytest.raises(ValueError, match="memory_attention_kernel"):
        Sam2Backend("absent.pt", "config.yaml", device="cpu", memory_attention_kernel="tf32")
