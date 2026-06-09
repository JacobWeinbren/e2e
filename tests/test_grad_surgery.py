import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e2e_dem_gf.model import losses as L


def test_projection_removes_conflict_exactly():
    gm = [torch.tensor([1.0, 0.0]), torch.tensor([2.0])]
    ga = [torch.tensor([-3.0, 1.0]), torch.tensor([1.0])]   # dot = -3 + 2 = -1
    out, conf = L.project_out_conflict(gm, ga)
    assert conf
    dot_after = sum((a * b).sum() for a, b in zip(gm, out))
    assert abs(float(dot_after)) < 1e-6   # conflict component exactly removed


def test_no_conflict_passthrough_and_none_handling():
    gm = [torch.tensor([1.0, 0.0]), None]
    ga = [torch.tensor([0.5, 7.0]), None]                   # dot = +0.5
    out, conf = L.project_out_conflict(gm, ga)
    assert not conf and torch.equal(out[0], ga[0]) and out[1] is None


def test_realized_step_always_descends_main_loss():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.tensor([1.0, 1.0]))
    main = (w ** 2).sum()                  # wants w -> 0
    aux = -3.0 * (w ** 2).sum()            # wants w -> inf, 3x stronger
    gm = torch.autograd.grad(main, [w], retain_graph=True)
    ga = torch.autograd.grad(aux, [w])
    ga, conf = L.project_out_conflict(gm, ga)
    assert conf
    d = gm[0] + ga[0]
    # descent guarantee: <d, g_main> >= ||g_main||^2 > 0
    assert float((d * gm[0]).sum()) >= float((gm[0] ** 2).sum()) - 1e-6
    w2 = (w - 0.1 * d).detach()
    assert float((w2 ** 2).sum()) < float((w.detach() ** 2).sum())
