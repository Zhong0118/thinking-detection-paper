"""Population version of the four token statistics, conditional on the observed prefixes."""
import torch


def moments(ref, inst, labels):
    # Same teacher-forced prefixes and independent Base draws as P01d LAPD.
    b, u = ref.float().log_softmax(-1), inst.float().log_softmax(-1)
    p = b.exp()
    out = {}
    for key, phi in [('fast', u), ('align', u-b), ('weighted', -u*u), ('lapd', -u*(u-b))]:
        observed = phi.gather(-1, labels.unsqueeze(-1)).sum(dtype=torch.float64)
        mean = (p*phi).sum(-1, keepdim=True)
        var = (p*(phi-mean).square()).sum(dtype=torch.float64)
        num = observed - mean.sum(dtype=torch.float64)
        sd = var.sqrt()
        out[key] = dict(num=num.item(), sd=sd.item(), z=(num/sd).item())
    return out
