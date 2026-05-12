"""
Spiking-style gating for opacity (same formulation as SpikingGS / Spiking-SplaTAM-SRTP).
Forward: (input >= thresh).float() * input; backward uses surrogate gradient for thresh.
"""

import torch


class SpikingNeuron(torch.autograd.Function):

    @staticmethod
    def forward(ctx, input, thresh):
        out = (input >= thresh).float()
        ctx.save_for_backward(input, out, thresh)
        return out * input

    @staticmethod
    def backward(ctx, grad_output):
        input, out, thresh = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad = grad_input * out
        lm = 10.0
        k = 0.1
        grad_Vth = -lm * input * grad_input * ((k - torch.abs(input - thresh)) / k ** 2).clamp(min=0)
        return grad, grad_Vth
