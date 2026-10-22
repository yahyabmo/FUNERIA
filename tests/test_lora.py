import pytest
torch=pytest.importorskip('torch')
from funeria.training.lora import inject_lora, LoRALinear
from funeria.training.checkpoints import save_adapters, load_adapters
from funeria.training.losses import masked_bce_dice


def test_lora_initial_identity_and_gradients():
    torch.manual_seed(0)
    model=torch.nn.Sequential(torch.nn.Linear(3,5),torch.nn.ReLU(),torch.nn.Linear(5,2))
    x=torch.randn(4,3); initial=model(x).detach()
    weights=model[0].weight.detach().clone()
    assert inject_lora(model,('0',),rank=2,alpha=4)==['0']
    torch.testing.assert_close(model(x), initial, rtol=0, atol=0)
    model(x).sum().backward()
    assert model[0].base.weight.grad is None
    assert model[0].B.grad.abs().sum()>0
    optim=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.01)
    optim.step()
    torch.testing.assert_close(model[0].base.weight,weights,rtol=0,atol=0)
    assert not torch.equal(model(x),initial)


def test_checkpoint_roundtrip(tmp_path):
    model=torch.nn.Sequential(torch.nn.Linear(3,2))
    inject_lora(model,('0',),rank=2)
    with torch.no_grad(): model[0].B.fill_(.2)
    path=tmp_path/'lora.pt'; save_adapters(model,path,'base_sha_example')
    x=torch.randn(3,3); expected=model(x).detach()
    with torch.no_grad(): model[0].B.zero_()
    load_adapters(model,path,'base_sha_example')
    torch.testing.assert_close(model(x),expected)
    with pytest.raises(ValueError): load_adapters(model,path,'wrong_base')


def test_lora_no_matching_layer():
    with pytest.raises(ValueError): inject_lora(torch.nn.Linear(2,2),('attn.qkv',))


def test_masked_loss_ignores_unknown_targets():
    logits=torch.tensor([0.,0.],requires_grad=True)
    target=torch.tensor([1.,999.]);valid=torch.tensor([True,False])
    loss=masked_bce_dice(logits,target,valid)
    loss.backward()
    assert logits.grad[1]==0
    with pytest.raises(ValueError): masked_bce_dice(logits,target,~torch.ones(2,dtype=torch.bool))
