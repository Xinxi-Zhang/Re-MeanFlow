import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from functools import partial
from transport import create_transport, Sampler

def forward_with_cfg(x, t, y, cfg_scale, model):
    t = 1.0 - t
    uncond_cls = torch.ones_like(y) * 1000
    
    model_pred = model(x, t, None, y)
    model_pred_uncond = model(x, t, None, uncond_cls)

    if isinstance(model_pred, tuple):
        model_pred = model_pred[0]
        model_pred_uncond = model_pred_uncond[0]

    cfg_model_pred = cfg_scale * (model_pred) + (1 - cfg_scale) * (model_pred_uncond)

    return -cfg_model_pred

def reverse_with_cfg(x, t, y, cfg_scale, model):
    
    model_pred = model(x, t, None, y)
    uncond_cls = torch.ones_like(y) * 1000
    model_pred_uncond = model(x, t, None, uncond_cls)

    if isinstance(model_pred, tuple):
        model_pred = model_pred[0]
        model_pred_uncond = model_pred_uncond[0]

    model_pred = cfg_scale * (model_pred) + (1 - cfg_scale) * (model_pred_uncond)

    return model_pred

def forward_with_random_cfg(x, t, y, cfg_scale, model):
    t = 1.0 - t
    uncond_cls = torch.randint(0, 1001, (y.shape[0],), device=x.device)
    w = 1 + cfg_scale * torch.rand(y.shape[0], device=x.device)
    w = w.view(-1, 1, 1, 1)
    
    model_pred = model(x, t, None, y)
    model_pred_uncond = model(x, t, None, uncond_cls)

    cfg_model_pred = w * (model_pred) + (1 - w) * (model_pred_uncond)

    return -cfg_model_pred

class Flow:
    def __init__(self,
                 model,
                 distll_model=None,
                 self_distill=False,
                 # data parameters
                 image_size = 32,
                 in_channel = 3,
                 # time parameters
                 p_std = 1.0, 
                 p_mean = -0.4, 
                 # loss parameters
                 consistency_ratio = 0.25, 
                 jvp_api = "autograd",
                 p = 2.0,
                 pc = 1e-3,
                 loss_type = "adaptive_loss_weight",
                 class_dropout = 0.1,
                 # cfg parameters
                 w = 3.0,
                 t_r_schedule = "uniform",
                 random_cfg = False):
        self.p_std = p_std
        self.p_mean = p_mean
        self.consistency_ratio = consistency_ratio
        self.p = p
        self.pc = pc
        self.loss_type = loss_type
        self.model = model
        self.distll_model = distll_model
        self.self_distill = self_distill
        self.w = w
        self.random_cfg = random_cfg
        self.class_dropout = class_dropout
        self.jvp_api = jvp_api
        self.image_size = image_size
        self.in_channel = in_channel
        self.t_r_schedule = t_r_schedule
        # initialize jvp function   
        if self.jvp_api == "functorch":
            self.jvp_fn = torch.func.jvp
            self.create_graph = False
        elif self.jvp_api == "autograd":
            self.jvp_fn = torch.autograd.functional.jvp
            self.create_graph = True
        else:
            raise ValueError(f"JVP API {self.jvp_api} not supported")
        
    def get_xt(self, x, n, t):
        t = t.view(-1, 1, 1, 1)
        return (1 - t) * x + t * n
    
    def mean_flatten(self, x):
        return x.mean(dim=(1, 2, 3))
    
    def sample_logit_normal(self, mean, std, shape, device):
        eps = torch.randn(shape, device=device)
        x = eps * std + mean  # X ~ N(mean, std^2)
        return torch.sigmoid(x)  # Y = sigmoid(X) ∈ (0, 1)

    def sample_t_and_r(self, bs, device):
        t = self.sample_logit_normal(self.p_mean, self.p_std, (bs,), device)
        r = self.sample_logit_normal(self.p_mean, self.p_std, (bs,), device)
        
        # make sure r < t
        t, r = torch.maximum(t, r), torch.minimum(t, r)

        mask = torch.rand(bs, device=device) < (1 - self.consistency_ratio)
        r[mask] = t[mask]

        return t, r
    
    def sample_t_and_r_uniform(self, bs, device):
        t = torch.rand(bs, device=device)
        r = t * torch.rand(bs, device=device)

        mask = torch.rand(bs, device=device) < (1 - self.consistency_ratio)
        r[mask] = t[mask]

        return t, r
    
    def get_loss(self, error):
        if self.loss_type == "adaptive_loss_weight":
            loss = torch.mean(error**2, dim=(1, 2, 3), keepdim=False)
            return loss.mean()
        else:
            raise ValueError(f"Loss type {self.loss_type} not supported")

    def loss(self, x, c):
        bs = x.shape[0]

        # sample t and r 
        if self.t_r_schedule == "uniform":
            t, r = self.sample_t_and_r_uniform(bs, x.device)
        elif self.t_r_schedule == "logit_normal":
            t, r = self.sample_t_and_r(bs, x.device)

        # auto mask 10% condition class 
        uncond = torch.ones_like(c, device=x.device)*1000
        class_dropout_mask = torch.rand(c.shape[0], device=x.device) < self.class_dropout
        c = torch.where(class_dropout_mask, uncond, c)

        # sample n from normal distribution
        n = torch.randn_like(x, device=x.device)
        xt = self.get_xt(x, n, t)

        v = n - x
        pred = self.model(xt, t, None, c)

        error = pred - v
        loss = self.get_loss(error)

        return loss
    
    def sample_sit_cfg(self, model, class_idx=[207, 360, 387, 974, 88, 979, 417, 279],w=1.0, n=None,device="cuda"):

        # set up sit sampling
        transport = create_transport()
        sampler = Sampler(transport)
        ODE_sampling_method = "dopri5" #@param ["dopri5", "euler", "rk4"]
        atol = 1e-6
        rtol = 1e-3
        num_sampling_steps = 256
        sample_fn = sampler.sample_ode(
            sampling_method=ODE_sampling_method,
            atol=atol,
            rtol=rtol,
            num_steps=num_sampling_steps)
        
        model.eval()
        if not isinstance(class_idx, torch.Tensor):
            c = torch.tensor(class_idx, device=device)
        else:
            c = class_idx.to(device)
        if n is None:
            n = torch.randn(len(class_idx), self.in_channel, self.image_size, self.image_size, device=device)
        
        model_kwargs = dict(y=c, cfg_scale=w)
        if self.random_cfg:
            forward_with_cfg_partial = partial(forward_with_random_cfg, model=model)
        else:
            forward_with_cfg_partial = partial(forward_with_cfg, model=model)
        with torch.no_grad():
            samples = sample_fn(n, forward_with_cfg_partial, **model_kwargs)[-1]

        return samples
    
    def sample_sit_cfg_reverse(self, model, class_idx=[207, 360, 387, 974, 88, 979, 417, 279],w=1.0, n=None, device="cuda", sampling_steps=256):

        # set up sit sampling
        transport = create_transport()
        sampler = Sampler(transport)
        ODE_sampling_method = "dopri5" #@param ["dopri5", "euler", "rk4"]
        atol = 1e-6
        rtol = 1e-3
        num_sampling_steps = sampling_steps
        sample_fn = sampler.sample_ode(
            sampling_method=ODE_sampling_method,
            atol=atol,
            rtol=rtol,
            num_steps=num_sampling_steps)
        
        model.eval()
        if not isinstance(class_idx, torch.Tensor):
            c = torch.tensor(class_idx, device=device)
        else:
            c = class_idx.to(device)
        if n is None:
            n = torch.randn(len(class_idx), self.in_channel, self.image_size, self.image_size, device=device)
        
        model_kwargs = dict(y=c, cfg_scale=w)
        forward_with_cfg_partial = partial(reverse_with_cfg, model=model)
        with torch.no_grad():
            samples = sample_fn(n, forward_with_cfg_partial, **model_kwargs)[-1]

        return samples

        