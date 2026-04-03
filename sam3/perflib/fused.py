# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

import torch
import torch.nn.functional as F

addmm_act_op = torch.ops.aten._addmm_activation


def addmm_act(activation, linear, mat1):
    if torch.is_grad_enabled():
        raise ValueError("Expected grad to be disabled.")
    self = linear.bias.detach()
    mat2 = linear.weight.detach()
    # Original path forced bfloat16 for _addmm_activation. When weights are float32
    # (typical inference), fc2 then sees bf16 activations vs float weights and crashes.
    dtype = mat2.dtype
    if dtype != torch.bfloat16:
        y = F.linear(mat1, mat2, self)
        if activation in [F.relu, torch.nn.ReLU]:
            y = F.relu(y)
        elif activation in [F.gelu, torch.nn.GELU]:
            y = F.gelu(y)
        else:
            raise ValueError(f"Unexpected activation {activation}")
        return y

    self = self.to(torch.bfloat16)
    mat1 = mat1.to(torch.bfloat16)
    mat2 = mat2.to(torch.bfloat16)
    mat1_flat = mat1.view(-1, mat1.shape[-1])
    if activation in [F.relu, torch.nn.ReLU]:
        y = addmm_act_op(self, mat1_flat, mat2.t(), beta=1, alpha=1, use_gelu=False)
        return y.view(mat1.shape[:-1] + (y.shape[-1],))
    if activation in [F.gelu, torch.nn.GELU]:
        y = addmm_act_op(self, mat1_flat, mat2.t(), beta=1, alpha=1, use_gelu=True)
        return y.view(mat1.shape[:-1] + (y.shape[-1],))
    raise ValueError(f"Unexpected activation {activation}")
