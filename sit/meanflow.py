import torch
import numpy as np
from functools import partial
from transport import create_transport, Sampler
from tqdm import tqdm
import scipy.stats as stats

def exponential_pdf(x, a):
    C = a / (np.exp(a) - 1)
    return C * np.exp(a * x)

# Define a custom probability density function
class ExponentialPDF(stats.rv_continuous):
    def _pdf(self, x, a):
        return exponential_pdf(x, a)

def sample_t_re2(exponential_pdf, num_samples, a):
    t = exponential_pdf.rvs(size=num_samples, a=a)
    t = torch.from_numpy(t).float()
    t = torch.cat([t, 1 - t], dim=0)
    t = t[torch.randperm(t.shape[0])]
    t = t[:num_samples]

    t_min = 1e-5
    t_max = 1-1e-5

    # Scale t to [t_min, t_max]
    t = t * (t_max - t_min) + t_min
    
    return t

if __name__ == '__main__':
    # Create an instance of the class
    exponential_distribution = ExponentialPDF(a=0, b=1, name='ExponentialPDF')

    num_samples = 1000
    a = 4
    samples = sample_t_re2(exponential_distribution, num_samples, a).numpy()


def forward_with_cfg(x, t, y, cfg_scale, model):
    t = 1.0 - t
    uncond_cls = torch.ones_like(y) * 1000
    
    model_pred = model(x, t, t, y)
    model_pred_uncond = model(x, t, t, uncond_cls)

    cfg_model_pred = cfg_scale * (model_pred) + (1 - cfg_scale) * (model_pred_uncond)

    return -cfg_model_pred

def kernel_fn( x, y,   flatten_dim, w, sigma=1.0):

        loss = (
                torch.clamp_min(
                    ((x - y) ** 2).flatten(flatten_dim).sum(-1)  , 1e-8
                )
            ).sqrt()   / (np.prod(y.shape[flatten_dim:])) / sigma
            
            
        ret = torch.exp(  -loss * w ) 
        return ret 

def kernel(
        x,
        y,   
        w=None, 
    ):

        # x: (t, b, ...)
        # y: (t, b, ...)
        x = x.unsqueeze(2)  # (t, b, 1, ...)
        y = y.unsqueeze(1)  # (t, 1, b, ...)
         
        if w is None:
            w = 1
        else:
            w = w[:, None, None]
            
        ret = kernel_fn(x, y,  flatten_dim=3,  w=w )

        return ret

def kernal_loss(f_st, f_sr, w=None):
          
        # MMD 
        inter_sample_sim = kernel(
            f_st ,
            f_st , 
            w=w,
        ) 

        inter_gt_sim = kernel(
            f_sr ,
            f_sr , 
            w=w,
        )  
        
        cross_sim = kernel(
            f_st ,
            f_sr , 
            w=w,
        ) 
             
        inter_sample_sim =inter_sample_sim.mean((1, 2)) 
        cross_sim = cross_sim.mean((1, 2))
        inter_gt_sim = inter_gt_sim.mean((1, 2))
            
        loss = inter_sample_sim + inter_gt_sim - 2 * cross_sim 

        return loss

def sample_posterior(x, c, encoder):
    mu, logvar = torch.chunk(encoder(x, None, None, c), 2, dim=1)
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std, device=x.device)
    z = mu + std * eps
    return z, mu, logvar

def build_edm_labels(c: torch.Tensor, num_classes: int = 1000):
    device = c.device

    labels = torch.eye(num_classes, device=device)
    zero = torch.zeros((1, num_classes), device=device)
    labels = torch.cat([labels, zero], dim=0)[c].contiguous()

    return labels

class MeanFlow:
    def __init__(self,
                 model,
                 distll_model=None,
                 v_model=None,
                 encoder=None,
                 kl_weight=30.0,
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
                 shadow_ema=None,
                 p = 2.0,
                 pc = 1e-3,
                 loss_type = "adaptive_loss_weight",
                 class_dropout = 0.1,
                 # cfg parameters
                 w = 1.0,
                 w_pi = 1.0,
                 t_r_schedule = "uniform",
                 random_cfg = False,
                 reverse_loss = False):
        self.p_std = p_std
        self.p_mean = p_mean
        self.consistency_ratio = consistency_ratio
        self.p = p
        self.pc = pc
        self.loss_type = loss_type
        self.model = model
        self.distll_model = distll_model
        self.shadow_ema = shadow_ema
        
        # vct
        self.encoder = encoder
        self.kl_weight = kl_weight
        self.reverse_loss = reverse_loss

        # rectified flow
        self.v_model = v_model

        # edm2
        self.min_sigma = 1e-8
        self.max_sigma = 80/81

        self.self_distill = self_distill
        self.w = w
        self.w_pi = w_pi
        self.random_cfg = random_cfg
        self.class_dropout = class_dropout
        self.jvp_api = jvp_api
        self.image_size = image_size
        self.in_channel = in_channel
        self.t_r_schedule = t_r_schedule
        self.exponential_distribution = ExponentialPDF(a=0, b=1, name='ExponentialPDF')
        self.descrete_t = sample_t_re2(self.exponential_distribution, 1000, 4).numpy()
        self.descrete_t[0] = self.max_sigma

        # initialize jvp function   
        if self.jvp_api == "functorch":
            self.jvp_fn = torch.func.jvp
            self.create_graph = False
        elif self.jvp_api == "autograd":
            self.jvp_fn = torch.autograd.functional.jvp
            self.create_graph = True
        else:
            raise ValueError(f"JVP API {self.jvp_api} not supported")
        
        self.min_sigma_cfg = 0.28/(1+0.28)
        self.max_sigma_cfg = 2.90/(1+2.90)

        self.max_t_cfg = 0.8
        self.min_t_cfg = 0.3
        self.test_flag = True
        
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

        return t, r, mask
    
    def sample_t_and_r_interval(self, bs, device):
        interval = self.sample_logit_normal(self.p_mean, self.p_std, (bs,), device)
        r = torch.rand(bs, device=device)
        t = r+interval

        #clamp r to [0, 1]
        r = torch.clamp(r, 1e-5, 1-1e-5)
        t = torch.clamp(t, 1e-5, 1-1e-5)

        mask = torch.rand(bs, device=device) < (1 - self.consistency_ratio)
        t[mask] = r[mask]

        return t, r, mask
    
    def sample_t_and_r_edm(self, bs, device):
        rnd_normal = torch.randn(bs, device=device)
        sigma = (rnd_normal * self.p_std + self.p_mean).exp()
        t = sigma / (1+sigma)

        rnd_normal = torch.randn(bs, device=device)
        sigma = (rnd_normal * self.p_std + self.p_mean).exp()
        r = sigma / (1+sigma)

        t, r = torch.maximum(t, r), torch.minimum(t, r)

        mask = torch.rand(bs, device=device) < (1 - self.consistency_ratio)
        r[mask] = t[mask]

        return t, r, mask
        
    def sample_t_and_r_uniform(self, bs, device):
        t = torch.rand(bs, device=device)
        r = t * torch.rand(bs, device=device)

        mask = torch.rand(bs, device=device) < (1 - self.consistency_ratio)
        r[mask] = t[mask]

        return t, r, mask
    
    def sample_t_and_r_re2(self, bs, device):
        a=4
        t = sample_t_re2(self.exponential_distribution, bs, a).numpy()
        t = torch.from_numpy(t).float().to(device)

        interval = self.sample_logit_normal(self.p_mean, self.p_std, (bs,), device)
        r = t - interval
        r = torch.clamp(r, 0, 1-1e-5)

        mask = torch.rand(bs, device=device) < (1 - self.consistency_ratio)
        r[mask] = t[mask]

        return t, r, mask
    
    def sample_t_and_r_re2_truncate(self, bs, device):
        a=4
        t = sample_t_re2(self.exponential_distribution, bs, a).numpy()
        t = torch.from_numpy(t).float().to(device)
        #t = torch.clamp(t, 0, self.max_sigma)

        interval = self.sample_logit_normal(self.p_mean, self.p_std, (bs,), device)
        r = t - interval
        r = torch.clamp(r, 0, 1-1e-5)
        
        # clamp those r with smaller than 0.4 to 0
        r = torch.where((t > 0.8) & (r < 0.4), torch.zeros_like(r, device=device), r)

        mask = torch.rand(bs, device=device) < (1 - self.consistency_ratio)
        r[mask] = t[mask]

        return t, r, mask
    
    def sample_t_and_r_re2_descrete(self, bs, device):
        t = self.descrete_t[torch.randint(0, 1000, (bs,))]
        t = torch.from_numpy(t).float().to(device)
        
        interval = self.sample_logit_normal(self.p_mean, self.p_std, (bs,), device)
        r = t - interval
        r = torch.clamp(r, 1e-5, 1-1e-5)

        mask = torch.rand(bs, device=device) < (1 - self.consistency_ratio)
        r[mask] = t[mask]

        return t, r, mask
    
    def get_loss(self, error, t=None):
        if self.loss_type == "adaptive_loss_weight":
            sq_norm_error = torch.mean(error**2, dim=(1, 2, 3), keepdim=False)
            weight = 1.0/(sq_norm_error + self.pc).pow(self.p)
            loss = weight.detach() * sq_norm_error #(=1)
            return loss.mean()
        elif self.loss_type == "edm":
            sq_norm_error = error**2
            t_data = 0.5 / (1-0.5)
            weight = (t**2 + t_data**2)/((t*t_data)**2)
            loss = weight * sq_norm_error
            loss = torch.mean(loss, dim=(1, 2, 3), keepdim=False)
        elif self.loss_type == "edm2":
            sq_norm_error = error**2
            sigma_data = 0.5
            sigma = t / (1-t)
            weight = (sigma**2 + sigma_data**2)/((sigma*sigma_data)**2)
            loss = weight * sq_norm_error
            loss = torch.mean(loss, dim=(1, 2, 3), keepdim=False)

            return loss.mean()
        else:
            raise ValueError(f"Loss type {self.loss_type} not supported")

    def loss(self, x, c, noise=None, accelerator=None, train_steps=None, accumulate_steps=1):
        bs = x.shape[0]

        # sample t and r 
        if self.t_r_schedule == "uniform":
            t, r, time_mask = self.sample_t_and_r_uniform(bs, x.device)
        elif self.t_r_schedule == "logit_normal":
            t, r, time_mask = self.sample_t_and_r(bs, x.device)
        elif self.t_r_schedule == "interval":
            t, r, time_mask = self.sample_t_and_r_interval(bs, x.device)
        elif self.t_r_schedule == "re2_truncate":
            t, r, time_mask = self.sample_t_and_r_re2_truncate(bs, x.device)

        uncond = torch.ones_like(c, device=x.device)*1000
        class_dropout_mask = torch.rand(c.shape[0], device=x.device) < self.class_dropout
        c = torch.where(class_dropout_mask, uncond, c)

        # sample n from normal distribution
        n = torch.randn_like(x, device=x.device) if noise is None else noise
        
        xt = self.get_xt(x, n, t)

        # loss computation
        if self.distll_model is not None:
            with torch.no_grad():
                #v = -self.distll_model(xt, 1-t, c) # distll model is trained to predict -v, might need to check again, and t is in [0, 1]
                v = self.distll_model(xt, t, None, c) # distll model is trained to predict -v, might need to check again, and t is in [0, 1]
        elif self.self_distill:
            with torch.no_grad():
                v_instance = n - x
                v_estimate = self.model(xt, t, t, c)
                v = (0.5 * v_instance) + (0.5 * v_estimate)
                v[time_mask] = v_instance[time_mask]
        else:
            v = n - x

        # apply cfg training when w > 1
        if not self.w_pi == 1.0:
            with torch.no_grad():
                u_uncond = self.model(xt, t, t, uncond)
                w = self.w
            
                k = 1 - w/self.w_pi
                u_cond = self.model(xt, t, t, c)
                v_hat = w * v + k * u_cond + (1 - w - k) * u_uncond
                v_hat = v_hat.detach()
        else:
            v_hat = v.detach()

        model_wrapper = partial(self.model, y=c)
        jvp_args = (
            lambda xt, t, r: model_wrapper(xt, t, r),
            (xt, t, r),
            (v_hat, torch.ones_like(t), torch.zeros_like(r))
        )
        if self.create_graph:
            u, dudt = self.jvp_fn(*jvp_args, create_graph=True)
        else:
            u, dudt = self.jvp_fn(*jvp_args)

        u_tgt = v_hat - (t - r).view(-1, 1, 1, 1) * dudt
        error = u - u_tgt.detach()

        loss = self.get_loss(error)
        mf_loss = loss

        return {"loss": loss, 
                "mf_loss": mf_loss,
                "kl_loss": None,
                "loss_rt": None}

    def loss_edm(self, x, c, noise=None, accelerator=None):
        bs = x.shape[0]

        # sample t and r 
        if self.t_r_schedule == "uniform":
            t, r, time_mask = self.sample_t_and_r_uniform(bs, x.device)
        elif self.t_r_schedule == "logit_normal":
            t, r, time_mask = self.sample_t_and_r(bs, x.device)
        elif self.t_r_schedule == "interval":
            t, r, time_mask = self.sample_t_and_r_interval(bs, x.device)
        elif self.t_r_schedule == "edm":
            t, r, time_mask = self.sample_t_and_r_edm(bs, x.device)
        elif self.t_r_schedule == "re2":
            t, r, time_mask = self.sample_t_and_r_re2(bs, x.device)
        elif self.t_r_schedule == "re2_descrete":
            t, r, time_mask = self.sample_t_and_r_re2_descrete(bs, x.device)
        elif self.t_r_schedule == "re2_truncate":
            t, r, time_mask = self.sample_t_and_r_re2_truncate(bs, x.device)

        uncond = torch.ones_like(c, device=x.device)*1000
        class_dropout_mask = torch.rand(c.shape[0], device=x.device) < self.class_dropout
        c = torch.where(class_dropout_mask, uncond, c)
        c = build_edm_labels(c)
        uncond = build_edm_labels(uncond)

        n = torch.randn_like(x, device=x.device) if noise is None else noise
        xt = self.get_xt(x, n, t)

        # loss computation
        if self.distll_model is not None:
            with torch.no_grad():
                sigma_ = t / (1-t)
                xt_ = xt / (1-t.view(-1, 1, 1, 1))
                D_x = self.distll_model(xt_, sigma_, c) # distll model is trained to predict -v, might need to check again, and t is in [0, 1]
                v = (xt - D_x) / t.view(-1, 1, 1, 1)
        else:
            v = n - x

        # apply cfg training when w > 1
        if not self.w_pi == 1.0:
    
            with torch.no_grad():
                if self.distll_model is not None:
                    u_uncond = -self.distll_model(xt, 1-t, uncond)
                else:
                    u_uncond = self.model(xt, t, t, uncond)
            if self.random_cfg:
                w = 1 + self.w * torch.rand(c.shape[0], device=x.device)
                w = w.view(-1, 1, 1, 1)
            else:
                w = self.w
            
                k = 1 - w/self.w_pi
                u_cond = self.model(xt, t, t, c)
                v_hat = w * v + k * u_cond + (1 - w - k) * u_uncond
                v_hat = v_hat.detach()
        else:
            v_hat = v.detach()
    
        
        # seperate the batch into two parts, one with time_mask == 1 (t=r), one with time_mask == 0 (t!=r)
        # split the batch into two parts, one with time_mask == 1 (t=r), one with time_mask == 0 (t!=r)
        #   OLD - Xinxi
        # x_tt, t_tt, r_tt, c_tt, v_hat_tt = xt[time_mask], t[time_mask], r[time_mask], c[time_mask], v_hat[time_mask]
        # x_tr, t_tr, r_tr, c_tr, v_hat_tr = xt[~time_mask], t[~time_mask], r[~time_mask], c[~time_mask], v_hat[~time_mask]
        # 
        # if not (~time_mask).any():
        #     loss_tr = torch.tensor(0.0, device=x.device)
        # else:
        #     # wrap model prediction
        #     model_wrapper = partial(self.model, y=c_tr)
        #     # compute jvp
        #     jvp_args = (
        #         lambda x_tr, t_tr, r_tr: model_wrapper(x_tr, t_tr, r_tr),
        #         (x_tr, t_tr, r_tr),
        #         (v_hat_tr, torch.ones_like(t_tr), torch.zeros_like(r_tr))
        #     )
        #     if self.create_graph:
        #         u_tr, dudt = self.jvp_fn(*jvp_args, create_graph=True)
        #     else:
        #         u_tr, dudt = self.jvp_fn(*jvp_args)
        # 
        #     # compute loss
        #     u_tgt = v_hat_tr - (t_tr - r_tr).view(-1, 1, 1, 1) * dudt
        #     error_tr = u_tr - u_tgt.detach()
        #     loss_tr = self.get_loss(error_tr)
        # 
        # # check if time mask is all false
        # if not time_mask.any():
        #     loss_tt = torch.tensor(0.0, device=x.device)
        # else:
        #     u_tt = self.model(x_tt, t_tt, r_tt, c_tt)
        #     error_tt = u_tt - v_hat_tt.detach()
        #     loss_tt = self.get_loss(error_tt)
        # 
        # loss = (loss_tr + loss_tt) / 2
        # mf_loss = loss_tr
        # 
        # return {"loss": loss, 
        #         "mf_loss": mf_loss,
        #         "kl_loss": kl_loss if self.encoder is not None else None,
        #         "loss_rt": loss_rt if self.reverse_loss else None}

        # NEW APPROACH: compute JVP on full batch, then apply masking
        # This avoids gradient computation issues with tensor splitting
        
        # wrap model prediction for full batch
        model_wrapper = partial(self.model, y=c)
        
        # compute jvp on full batch
        jvp_args = (
            lambda xt, t, r: model_wrapper(xt, t, r),
            (xt, t, r),
            (v_hat, torch.ones_like(t), torch.zeros_like(r))
        )
        if self.create_graph:
            u_full, dudt_full = self.jvp_fn(*jvp_args, create_graph=True)
        else:
            u_full, dudt_full = self.jvp_fn(*jvp_args)

        # Apply masking to results
        # For consistency loss (t != r)
        if (~time_mask).any():
            u_tr = u_full[~time_mask]
            dudt_tr = dudt_full[~time_mask]
            t_tr = t[~time_mask]
            r_tr = r[~time_mask]
            v_hat_tr = v_hat[~time_mask]
            
            u_tgt_tr = v_hat_tr - (t_tr - r_tr).view(-1, 1, 1, 1) * dudt_tr
            error_tr = u_tr - u_tgt_tr.detach()
            loss_tr = self.get_loss(error_tr, t_tr)
        else:
            loss_tr = torch.tensor(0.0, device=x.device)

        # For direct loss (t == r)
        if time_mask.any():
            u_tt = u_full[time_mask]
            v_hat_tt = v_hat[time_mask]
            
            error_tt = u_tt - v_hat_tt.detach()
            loss_tt = self.get_loss(error_tt, t[time_mask])
            loss = (loss_tr + loss_tt) / 2
        else:
            loss_tt = torch.tensor(0.0, device=x.device)
            loss = loss_tr

        mf_loss = loss_tr


        return {"loss": loss, 
                "mf_loss": mf_loss,
                "kl_loss": kl_loss if self.encoder is not None else None,
                "loss_rt": loss_rt if self.reverse_loss else None}

        # wrap model prediction
        model_wrapper = partial(self.model, y=c)
        # compute jvp
        jvp_args = (
            lambda xt, t, r: model_wrapper(xt, t, r),
            (xt, t, r),
            (v_hat, torch.ones_like(t), torch.zeros_like(r))
        )
        if self.create_graph:
            u, dudt = self.jvp_fn(*jvp_args, create_graph=True)
        else:
            u, dudt = self.jvp_fn(*jvp_args)

        # compute loss
        u_tgt = v_hat - (t - r).view(-1, 1, 1, 1) * dudt
        error = u - u_tgt.detach()

        loss = self.get_loss(error)
        mf_loss = loss

        #if accelerator.is_main_process: 
        #     print(loss, u.mean(), u_tgt.mean(), dudt.mean())

        return {"loss": loss, 
                "mf_loss": mf_loss,
                "kl_loss": kl_loss if self.encoder is not None else None,
                "loss_rt": loss_rt if self.reverse_loss else None}
    
    def loss_re(self, x, c, noise=None, accelerator=None):
        bs = x.shape[0]
        n = noise

        t, r, time_mask = self.sample_t_and_r_re2_truncate(bs, x.device)

        uncond = torch.ones_like(c, device=x.device)*1000
        class_dropout_mask = torch.rand(c.shape[0], device=x.device) < self.class_dropout
        c = torch.where(class_dropout_mask, uncond, c)
        c = build_edm_labels(c)
        uncond = build_edm_labels(uncond)
        xt = self.get_xt(x, n, t)

        v = n - x

        u = self.model(xt, t, t, c)
        data_dim = u.shape[1] * u.shape[2] * u.shape[3]
        huber_c = 0.00054 * data_dim
        loss = torch.sum((u - v)**2, dim = (1, 2, 3))
        loss = torch.sqrt(loss + huber_c**2) - huber_c
        loss = loss / data_dim
        loss = torch.mean(loss)
        mf_loss = loss

        # u = self.model(xt, t, t, c)
        # error = u - v
        # loss = self.get_loss(error)
        # mf_loss = loss

        return {"loss": loss, 
                "mf_loss": mf_loss,
                "kl_loss": kl_loss if self.encoder is not None else None,
                "loss_rt": loss_rt if self.reverse_loss else None}
    
    def loss_re_sit(self, x, c, noise=None, accelerator=None):
        bs = x.shape[0]
        n = noise

        t, r, time_mask = self.sample_t_and_r_re2_truncate(bs, x.device)

        uncond = torch.ones_like(c, device=x.device)*1000
        class_dropout_mask = torch.rand(c.shape[0], device=x.device) < self.class_dropout
        c = torch.where(class_dropout_mask, uncond, c)
        uncond = build_edm_labels(uncond)
        xt = self.get_xt(x, n, t)

        v = n - x

        u = self.model(xt, t, t, c)
        data_dim = u.shape[1] * u.shape[2] * u.shape[3]
        huber_c = 0.00054 * data_dim
        loss = torch.sum((u - v)**2, dim = (1, 2, 3))
        loss = torch.sqrt(loss + huber_c**2) - huber_c
        loss = loss / data_dim
        loss = torch.mean(loss)
        mf_loss = loss

        # u = self.model(xt, t, t, c)
        # error = u - v
        # loss = self.get_loss(error)
        # mf_loss = loss

        return {"loss": loss, 
                "mf_loss": mf_loss,
                "kl_loss": kl_loss if self.encoder is not None else None,
                "loss_rt": loss_rt if self.reverse_loss else None}

    def loss_edm_2(self, x, c, noise=None, accelerator=None):
        bs = x.shape[0]

        # sample t and r 
        if self.t_r_schedule == "uniform":
            t, r, time_mask = self.sample_t_and_r_uniform(bs, x.device)
        elif self.t_r_schedule == "logit_normal":
            t, r, time_mask = self.sample_t_and_r(bs, x.device)
        elif self.t_r_schedule == "interval":
            t, r, time_mask = self.sample_t_and_r_interval(bs, x.device)
        elif self.t_r_schedule == "edm":
            t, r, time_mask = self.sample_t_and_r_edm(bs, x.device)

        uncond = torch.ones_like(c, device=x.device)*1000
        class_dropout_mask = torch.rand(c.shape[0], device=x.device) < self.class_dropout
        c = torch.where(class_dropout_mask, uncond, c)
        c = build_edm_labels(c)
        uncond = build_edm_labels(uncond)

        n = torch.randn_like(x, device=x.device) if noise is None else noise
        xt = self.get_xt(x, n, t)

        # loss computation
        if self.distll_model is not None:
            with torch.no_grad():
                sigma_ = t / (1-t)
                xt_ = xt / (1-t.view(-1, 1, 1, 1))
                D_x = self.distll_model(xt_, sigma_, c) # distll model is trained to predict -v, might need to check again, and t is in [0, 1]
                v = (xt - D_x) / t.view(-1, 1, 1, 1)
        else:
            v = n - x

        # apply cfg training when w > 1
        if not self.w_pi == 1.0:
            mask = (t > self.max_sigma_cfg) | (t < self.min_sigma_cfg)
    
            with torch.no_grad():
                if self.distll_model is not None:
                    u_uncond = -self.distll_model(xt, 1-t, uncond)
                else:
                    u_uncond = self.model(xt, t, t, uncond)
            if self.random_cfg:
                w = 1 + self.w * torch.rand(c.shape[0], device=x.device)
                w = w.view(-1, 1, 1, 1)
            else:
                w = self.w
            
                k = 1 - w/self.w_pi
                u_cond = self.model(xt, t, t, c)
                v_hat = w * v + k * u_cond + (1 - w - k) * u_uncond
                v_hat = torch.where(mask.view(-1, 1, 1, 1), v_hat, v)
                v_hat = v_hat.detach()
        else:
            v_hat = v.detach()

        # wrap model prediction
        model_wrapper = partial(self.model, y=c)
        # compute jvp
        jvp_args = (
            lambda xt, t, r: model_wrapper(xt, t, r),
            (xt, t, r),
            (v_hat, torch.ones_like(t), torch.zeros_like(r))
        )
        if self.create_graph:
            u, dudt = self.jvp_fn(*jvp_args, create_graph=True)
        else:
            u, dudt = self.jvp_fn(*jvp_args)

        # compute loss
        u_tgt = v_hat - (t - r).view(-1, 1, 1, 1) * dudt
        error = u - u_tgt.detach()

        loss = self.get_loss(error) + torch.mean(dudt**2)*1e-3
        mf_loss = loss

        #if accelerator.is_main_process: 
        #     print(loss, u.mean(), u_tgt.mean(), dudt.mean())

        return {"loss": loss, 
                "mf_loss": mf_loss,
                "kl_loss": kl_loss if self.encoder is not None else None,
                "loss_rt": loss_rt if self.reverse_loss else None}
        
    def loss_edm_3(self, x, c, noise=None, accelerator=None):
        bs = x.shape[0]

        # sample t and r 
        if self.t_r_schedule == "uniform":
            t, r, time_mask = self.sample_t_and_r_uniform(bs, x.device)
        elif self.t_r_schedule == "logit_normal":
            t, r, time_mask = self.sample_t_and_r(bs, x.device)
        elif self.t_r_schedule == "interval":
            t, r, time_mask = self.sample_t_and_r_interval(bs, x.device)
        elif self.t_r_schedule == "edm":
            t, r, time_mask = self.sample_t_and_r_edm(bs, x.device)


        uncond = torch.ones_like(c, device=x.device)*1000
        class_dropout_mask = torch.rand(c.shape[0], device=x.device) < self.class_dropout
        c = torch.where(class_dropout_mask, uncond, c)
        c = build_edm_labels(c)
        uncond = build_edm_labels(uncond)

        n = torch.randn_like(x, device=x.device) if noise is None else noise
        xt = self.get_xt(x, n, t)

        # loss computation
        v = n - x

        # apply cfg training when w > 1
        if not self.w_pi == 1.0:
            mask = (t > self.max_sigma_cfg) | (t < self.min_sigma_cfg)
    
            with torch.no_grad():
                u_uncond = self.model(xt, t, t, uncond)
            if self.random_cfg:
                w = 1 + self.w * torch.rand(c.shape[0], device=x.device)
                w = w.view(-1, 1, 1, 1)
            else:
                w = self.w
            
                k = 1 - w/self.w_pi
                u_cond = self.model(xt, t, t, c)
                v_hat = w * v + k * u_cond + (1 - w - k) * u_uncond
                v_hat = torch.where(mask.view(-1, 1, 1, 1), v_hat, v)
                v_hat = v_hat.detach()
        else:
            v_hat = v.detach()

        # wrap model prediction
        with torch.no_grad():
            model_wrapper = partial(self.distll_model, y=c)
            # compute jvp
            jvp_args = (
                lambda xt, t, r: model_wrapper(xt, t, r),
                (xt, t, r),
                (v_hat, torch.ones_like(t), torch.zeros_like(r))
            )
            if self.create_graph:
                _, dudt = self.jvp_fn(*jvp_args, create_graph=True)
            else:
                _, dudt = self.jvp_fn(*jvp_args)
        
        u = self.model(xt, t, r, c)

        # compute loss
        u_tgt = v_hat - (t - r).view(-1, 1, 1, 1) * dudt
        error = u - u_tgt.detach()

        loss = self.get_loss(error)

        mf_loss = loss

        #if accelerator.is_main_process: 
        #     print(loss, u.mean(), u_tgt.mean(), dudt.mean())

        return {"loss": loss, 
                "mf_loss": mf_loss,
                "kl_loss": kl_loss if self.encoder is not None else None,
                "loss_rt": loss_rt if self.reverse_loss else None}

    def loss_edm_test(self, x, c, noise=None, accelerator=None):
        bs = x.shape[0]

        if self.test_flag:
            self.consistency_ratio = 1.0

            # sample t and r 
            if self.t_r_schedule == "uniform":
                t, r, time_mask = self.sample_t_and_r_uniform(bs, x.device)
            elif self.t_r_schedule == "logit_normal":
                t, r, time_mask = self.sample_t_and_r(bs, x.device)
            elif self.t_r_schedule == "interval":
                t, r, time_mask = self.sample_t_and_r_interval(bs, x.device)
            elif self.t_r_schedule == "edm":
                t, r, time_mask = self.sample_t_and_r_edm(bs, x.device)
            
            uncond = torch.ones_like(c, device=x.device)*1000
            class_dropout_mask = torch.rand(c.shape[0], device=x.device) < self.class_dropout
            c = torch.where(class_dropout_mask, uncond, c)
            c = build_edm_labels(c)
            uncond = build_edm_labels(uncond)

            n = torch.randn_like(x, device=x.device) if noise is None else noise
            xt = self.get_xt(x, n, t)

            # loss computation
            if self.distll_model is not None:
                with torch.no_grad():
                    sigma_ = t / (1-t)
                    xt_ = xt / (1-t.view(-1, 1, 1, 1))
                    D_x = self.distll_model(xt_, sigma_, c) # distll model is trained to predict -v, might need to check again, and t is in [0, 1]
                    v = (xt - D_x) / t.view(-1, 1, 1, 1)
            else:
                v = n - x

            # apply cfg training when w > 1
            if not self.w_pi == 1.0:
                mask = (t > self.max_sigma_cfg) | (t < self.min_sigma_cfg)
        
                with torch.no_grad():
                    if self.distll_model is not None:
                        u_uncond = -self.distll_model(xt, 1-t, uncond)
                    else:
                        u_uncond = self.model(xt, t, t, uncond)
                if self.random_cfg:
                    w = 1 + self.w * torch.rand(c.shape[0], device=x.device)
                    w = w.view(-1, 1, 1, 1)
                else:
                    w = self.w
                
                    k = 1 - w/self.w_pi
                    u_cond = self.model(xt, t, t, c)
                    v_hat = w * v + k * u_cond + (1 - w - k) * u_uncond
                    v_hat = torch.where(mask.view(-1, 1, 1, 1), v_hat, v)
                    v_hat = v_hat.detach()
            else:
                v_hat = v.detach()

            self.test_x = x.clone()
            self.test_n = n.clone()
            self.test_t = t.clone()
            self.test_r = r.clone()
            self.test_xt = xt.clone()
            self.test_v_hat = v_hat.clone()
            self.test_c = c.clone()
            self.test_time_mask = time_mask.clone()
        
        else:
            x = self.test_x
            n = self.test_n
            t = self.test_t
            r = self.test_r
            xt = self.test_xt
            time_mask = self.test_time_mask
            v_hat = self.test_v_hat
            c = self.test_c

        # wrap model prediction
        model_wrapper = partial(self.model, y=c)
        # compute jvp
        jvp_args = (
            lambda xt, t, r: model_wrapper(xt, t, r),
            (xt, t, r),
            (v_hat, torch.ones_like(t), torch.zeros_like(r))
        )
        if self.create_graph:
            u, dudt = self.jvp_fn(*jvp_args, create_graph=True)
        else:
            u, dudt = self.jvp_fn(*jvp_args)
        
        u_tgt = v_hat - (t - r).view(-1, 1, 1, 1) * dudt

        if self.test_flag:
            self.test_u = u.clone()
            self.test_dudt = dudt.clone()
            self.test_u_tgt = u_tgt.clone()
            self.test_flag = False
        
        u_diff = (u - self.test_u).norm(2)
        u_tgt_diff = (u_tgt - self.test_u_tgt).norm(2)
        dudt_diff = (dudt - self.test_dudt).norm(2)

        self.test_u = u.clone()
        self.test_dudt = dudt.clone()
        self.test_u_tgt = u_tgt.clone()

        return {
            "t_max": t.max().item(),
            "r_max": r.max().item(),
            "u_diff": u_diff.item(),
            "dudt_diff": dudt_diff.item(),
            "u_tgt_diff": u_tgt_diff.item()
        }
    
    def shadow_loss(self, x, c, noise=None):
        bs = x.shape[0]

        # sample t and r 
        if self.t_r_schedule == "uniform":
            t, r, time_mask = self.sample_t_and_r_uniform(bs, x.device)
        elif self.t_r_schedule == "logit_normal":
            t, r, time_mask = self.sample_t_and_r(bs, x.device)

        uncond = torch.ones_like(c, device=x.device)*1000
        class_dropout_mask = torch.rand(c.shape[0], device=x.device) < self.class_dropout
        c = torch.where(class_dropout_mask, uncond, c)

        n = torch.randn_like(x, device=x.device) if noise is None else noise
        xt = self.get_xt(x, n, t)

        v = n - x

        # apply cfg training when w > 1
        if not self.w == 1.0:
            with torch.no_grad():
                if self.distll_model is not None:
                    u_uncond = -self.distll_model(xt, 1-t, uncond)
                else:
                    u_uncond = self.shadow_ema(xt, t, t, uncond)
            if self.random_cfg:
                w = 1 + self.w * torch.rand(c.shape[0], device=x.device)
                w = w.view(-1, 1, 1, 1)
            else:
                w = self.w
            
                k = 1 - w/self.w_pi
                u_cond = self.shadow_ema(xt, t, t, c)
                v_hat = w * v + k * u_cond + (1 - w - k) * u_uncond
                v_hat = v_hat.detach()
        else:
            v_hat = v.detach()

        # split the batch into two parts, one with time_mask == 1 (t=r), one with time_mask == 0 (t!=r)
        x_tt, t_tt, r_tt, c_tt, v_hat_tt = xt[time_mask], t[time_mask], r[time_mask], c[time_mask], v_hat[time_mask]
        x_tr, t_tr, r_tr, c_tr, v_hat_tr = xt[~time_mask], t[~time_mask], r[~time_mask], c[~time_mask], v_hat[~time_mask]

        if not (~time_mask).any():
            loss_tr = torch.tensor(0.0, device=x.device)
        else:
            # wrap model prediction
            model_wrapper = partial(self.shadow_ema, y=c_tr)
            # compute jvp
            jvp_args = (
                lambda x_tr, t_tr, r_tr: model_wrapper(x_tr, t_tr, r_tr),
                (x_tr, t_tr, r_tr),
                (v_hat_tr, torch.ones_like(t_tr), torch.zeros_like(r_tr))
            )
            if self.create_graph:
                u_tr, dudt = self.jvp_fn(*jvp_args, create_graph=True)
            else:
                u_tr, dudt = self.jvp_fn(*jvp_args)

            # compute loss
            u_tgt = v_hat_tr - (t_tr - r_tr).view(-1, 1, 1, 1) * dudt
            error_tr = u_tr - u_tgt.detach()
            loss_tr = self.get_loss(error_tr)

        # check if time mask is all false
        if not time_mask.any():
            loss_tt = torch.tensor(0.0, device=x.device)
        else:
            u_tt = self.model(x_tt, t_tt, r_tt, c_tt)
            error_tt = u_tt - v_hat_tt.detach()
            loss_tt = self.get_loss(error_tt)

        mf_loss = (loss_tr + loss_tt) / 2

        if self.encoder is not None:
            loss = mf_loss + kl_loss*self.kl_weight/1000
        elif self.reverse_loss:
            loss = mf_loss + loss_rt
        else:
            loss = mf_loss

        return {"loss": loss, 
                "mf_loss": mf_loss,
                "kl_loss": kl_loss if self.encoder is not None else None,
                "loss_rt": loss_rt if self.reverse_loss else None}
    
    def newton_loss(self, x, c):
        bs = x.shape[0]

        # sample t and r 
        if self.t_r_schedule == "uniform":
            t, r, time_mask = self.sample_t_and_r_uniform(bs, x.device)
        elif self.t_r_schedule == "logit_normal":
            t, r, time_mask = self.sample_t_and_r(bs, x.device)

        # auto mask 10% condition class 
        uncond = torch.ones_like(c, device=x.device)*1000
        class_dropout_mask = torch.rand(c.shape[0], device=x.device) < self.class_dropout
        c = torch.where(class_dropout_mask, uncond, c)

        # sample n from normal distribution
        n = torch.randn_like(x, device=x.device)
        xt = self.get_xt(x, n, t)

        # loss computation
        if self.distll_model is not None:
            with torch.no_grad():
                v = -self.distll_model(xt, 1-t, c) # distll model is trained to predict -v, might need to check again, and t is in [0, 1]
        elif self.self_distill:
            with torch.no_grad():
                v_instance = n - x
                v_estimate = self.model(xt, t, t, c)
                v = (0.5 * v_instance) + (0.5 * v_estimate)
                v[time_mask] = v_instance[time_mask]
        else:
            v = n - x

        # apply cfg training when w > 1
        if self.w > 1:
            with torch.no_grad():
                if self.distll_model is not None:
                    u_uncond = -self.distll_model(xt, 1-t, uncond)
                else:
                    u_uncond = self.model(xt, t, t, uncond)
            if self.random_cfg:
                w = 1 + self.w * torch.rand(c.shape[0], device=x.device)
                w = w.view(-1, 1, 1, 1)
            else:
                w = self.w
            v_hat = w * v + (1 - w) * u_uncond
            v_hat = v_hat.detach()
        else:
            v_hat = v.detach()
        
        # split the batch into two parts, one with time_mask == 1 (t=r), one with time_mask == 0 (t!=r)
        x_tt, t_tt, r_tt, c_tt, v_hat_tt = xt[time_mask], t[time_mask], r[time_mask], c[time_mask], v_hat[time_mask]
        x_tr, t_tr, r_tr, c_tr, v_hat_tr = xt[~time_mask], t[~time_mask], r[~time_mask], c[~time_mask], v_hat[~time_mask]

        # approximate jvp
        delta = 1e-5
        u_tr = self.model(x_tr, t_tr, r_tr, c_tr)
        v_back = self.model(x_tr, t_tr, t_tr, c_tr)
        x_tr_back = x_tr - v_back * delta
        u_back = self.model(x_tr_back, t_tr-delta, r_tr, c_tr)
        dudt = (u_tr - u_back) / delta

        # compute loss
        u_tgt = v_hat_tr - (t_tr - r_tr).view(-1, 1, 1, 1) * dudt
        error_tr = u_tr - u_tgt.detach()
        loss_tr = self.get_loss(error_tr)

        u_tt = self.model(x_tt, t_tt, r_tt, c_tt)
        error_tt = u_tt - v_hat_tt.detach()
        loss_tt = self.get_loss(error_tt)

        loss = (loss_tr + loss_tt) / 2

        return loss
    
    def mmd_loss(self, x, c):
        bs = x.shape[0]

        # sample t and r 
        if self.t_r_schedule == "uniform":
            t, r, time_mask = self.sample_t_and_r_uniform(bs, x.device)
        elif self.t_r_schedule == "logit_normal":
            t, r, time_mask = self.sample_t_and_r(bs, x.device)

        # auto mask 10% condition class 
        uncond = torch.ones_like(c, device=x.device)*1000
        class_dropout_mask = torch.rand(c.shape[0], device=x.device) < self.class_dropout
        c = torch.where(class_dropout_mask, uncond, c)

        # sample n from normal distribution
        #n = torch.randn_like(x, device=x.device)
        n = x + self.model(x, torch.zeros_like(t, device=x.device), torch.ones_like(r, device=x.device), c)
        #n = 0.5 * n_reverse + 0.5 * n

        mmd_loss = kernal_loss(n, torch.randn_like(x, device=x.device)).mean()
        #n = n.detach()
        xt = self.get_xt(x, n, t)

        # loss computation
        if self.distll_model is not None:
            with torch.no_grad():
                v = -self.distll_model(xt, 1-t, c) # distll model is trained to predict -v, might need to check again, and t is in [0, 1]
        elif self.self_distill:
            with torch.no_grad():
                v_instance = n - x
                v_estimate = self.model(xt, t, t, c)
                v = (0.5 * v_instance) + (0.5 * v_estimate)
                v[time_mask] = v_instance[time_mask]
        else:
            v = n - x

        # apply cfg training when w > 1
        if self.w > 1:
            with torch.no_grad():
                if self.distll_model is not None:
                    u_uncond = -self.distll_model(xt, 1-t, uncond)
                else:
                    u_uncond = self.model(xt, t, t, uncond)
            if self.random_cfg:
                w = 1 + self.w * torch.rand(c.shape[0], device=x.device)
                w = w.view(-1, 1, 1, 1)
            else:
                w = self.w
            v_hat = w * v + (1 - w) * u_uncond
            v_hat = v_hat.detach()
        else:
            v_hat = v.detach()
        
        # split the batch into two parts, one with time_mask == 1 (t=r), one with time_mask == 0 (t!=r)
        x_tt, t_tt, r_tt, c_tt, v_hat_tt = xt[time_mask], t[time_mask], r[time_mask], c[time_mask], v_hat[time_mask]
        x_tr, t_tr, r_tr, c_tr, v_hat_tr = xt[~time_mask], t[~time_mask], r[~time_mask], c[~time_mask], v_hat[~time_mask]

        # wrap model prediction
        model_wrapper = partial(self.model, y=c_tr)
        # compute jvp
        jvp_args = (
            lambda x_tr, t_tr, r_tr: model_wrapper(x_tr, t_tr, r_tr),
            (x_tr, t_tr, r_tr),
            (v_hat_tr, torch.ones_like(t_tr), torch.zeros_like(r_tr))
        )
        if self.create_graph:
            u_tr, dudt = self.jvp_fn(*jvp_args, create_graph=True)
        else:
            u_tr, dudt = self.jvp_fn(*jvp_args)

        # compute loss
        u_tgt = v_hat_tr - (t_tr - r_tr).view(-1, 1, 1, 1) * dudt
        error_tr = u_tr - u_tgt.detach()
        loss_tr = self.get_loss(error_tr)

        u_tt = self.model(x_tt, t_tt, r_tt, c_tt)
        error_tt = u_tt - v_hat_tt.detach()
        loss_tt = self.get_loss(error_tt)

        loss = (loss_tr + loss_tt) / 2 + mmd_loss * 1

        return loss, mmd_loss

    #########################################################
    # Sampling Methods
    #########################################################
    def sample_one_step(self, model, class_idx=[207, 360, 387, 974, 88, 979, 417, 279], w=1.0, n=None,device="cuda"):
        if self.v_model is not None:
            return self.sample_one_step_v(self.v_model, class_idx, n, device)

        model.eval()
        if not isinstance(class_idx, torch.Tensor):
            c = torch.tensor(class_idx, device=device)
        else:
            c = class_idx.to(device)
        if n is None:
            n = torch.randn(len(class_idx), self.in_channel, self.image_size, self.image_size, device=device)
        t = torch.ones(c.shape[0], device=device)  
        r = torch.zeros(c.shape[0], device=device)
        x = n - model(n, t, r, c)
        return x

    
    def sample_one_step_edm(self, model, class_idx=[207, 360, 387, 974, 88, 979, 417, 279], w=1.0, n=None,device="cuda"):

        model.eval()
        if not isinstance(class_idx, torch.Tensor):
            c = torch.tensor(class_idx, device=device)
        else:
            c = class_idx.to(device)
        
        c = build_edm_labels(c)
        if n is None:
            n = torch.randn(len(class_idx), self.in_channel, self.image_size, self.image_size, device=device)
        
        # scale n to the correcponded edm range [0.002, 80.0]
        t = torch.ones(c.shape[0], device=device)  
        t = t.clamp(0.0, self.max_sigma)
        #n = n * t.view(-1, 1, 1, 1)
        
        r = torch.zeros(c.shape[0], device=device)
        #x = n - model(n, t, r, c) * t.view(-1, 1, 1, 1)
        x = n - model(n, t, r, c)
        return x
    
    def sample_one_step_re(self, model, class_idx=[207, 360, 387, 974, 88, 979, 417, 279], w=1.0, n=None,device="cuda"):

        model.eval()
        if not isinstance(class_idx, torch.Tensor):
            c = torch.tensor(class_idx, device=device)
        else:
            c = class_idx.to(device)
        
        c = build_edm_labels(c)
        if n is None:
            n = torch.randn(len(class_idx), self.in_channel, self.image_size, self.image_size, device=device)
        
        # scale n to the correcponded edm range [0.002, 80.0]
        t = torch.ones(c.shape[0], device=device)  
        t = t.clamp(0.0, self.max_sigma)
        x = n - model(n, t, t, c)
        return x
    
    def sample_one_step_re_sit(self, model, class_idx=[207, 360, 387, 974, 88, 979, 417, 279], w=1.0, n=None,device="cuda"):

        model.eval()
        if not isinstance(class_idx, torch.Tensor):
            c = torch.tensor(class_idx, device=device)
        else:
            c = class_idx.to(device)

        if n is None:
            n = torch.randn(len(class_idx), self.in_channel, self.image_size, self.image_size, device=device)
        
        # scale n to the correcponded edm range [0.002, 80.0]
        t = torch.ones(c.shape[0], device=device)  
        t = t.clamp(0.0, self.max_sigma)
        x = n - model(n, t, t, c)
        return x
    
    def sample_two_step_edm(self, model, class_idx=[207, 360, 387, 974, 88, 979, 417, 279], w=1.0, n=None,  device="cuda"):

        model.eval()
        if not isinstance(class_idx, torch.Tensor):
            c = torch.tensor(class_idx, device=device)
        else:
            c = class_idx.to(device)
        if n is None:
            n = torch.randn(len(class_idx), self.in_channel, self.image_size, self.image_size, device=device)
        
        c = build_edm_labels(c)
        
        t = torch.ones(c.shape[0], device=device)  

        t = t.clamp(0.0, self.max_sigma)
        
        r_mid, _, _ = self.sample_t_and_r_edm(c.shape[0], device)
        x_mid = n - (t-r_mid).view(-1, 1, 1, 1) * model(n, t, r_mid, c)

        r_end = torch.zeros_like(t, device=device)
        x_end = x_mid - (r_mid).view(-1, 1, 1, 1) * model(x_mid, r_mid, r_end, c)

        x = x_end
        return x
    
    def sample_edm(self, model, class_idx=[207, 360, 387, 974, 88, 979, 417, 279], w=1.0, n=None, device="cuda"):

        model.eval()
        if not isinstance(class_idx, torch.Tensor):
            c = torch.tensor(class_idx, device=device)
        else:
            c = class_idx.to(device)
        
        c = build_edm_labels(c)
        if n is None:
            n = torch.randn(len(class_idx), self.in_channel, self.image_size, self.image_size, device=device)
        
        sigma_max = 80
        sigma_min = 0.002
        rho = 7
        num_steps = 32

        step_indices = torch.arange(num_steps, dtype=n.dtype, device=device)
        t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
        t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])]) # t_N = 0

        # Main sampling loop.
        x_next = n.to(n.dtype) * t_steps[0]

        def denoise(net, x, t):
            Dx = net(x, t, t, c).to(x.dtype)
            return Dx

        for i, (t_cur, t_next) in tqdm(enumerate(zip(t_steps[:-1], t_steps[1:]))): # 0, ..., N-1
            # convert t to flow matching range
            t_cur_ = t_cur / (1+t_cur)
            t_next_ = t_next / (1+t_next)

            x_cur = x_next

            t_hat = t_cur
            x_hat = x_cur

            # Euler step.
            d_cur = (x_hat - denoise(model, x_hat, t_cur_)) / t_hat
            x_next = x_hat + (t_next - t_hat) * d_cur

            if i < num_steps - 1:
                d_prime = (x_next - denoise(model, x_next, t_next_)) / t_next
                x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)
        
        return x_next
    
    def sample_edm_re(self, model, class_idx=[207, 360, 387, 974, 88, 979, 417, 279], w=1.0, n=None,device="cuda"):

        model.eval()
        if not isinstance(class_idx, torch.Tensor):
            c = torch.tensor(class_idx, device=device)
        else:
            c = class_idx.to(device)
        
        c = build_edm_labels(c)
        if n is None:
            n = torch.randn(len(class_idx), self.in_channel, self.image_size, self.image_size, device=device)
        
        sigma_max = 80
        sigma_min = 0.002
        t_max = 80/81
        rho = 7
        num_steps = 32

        step_indices = torch.arange(num_steps, dtype=n.dtype, device=device)
        t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
        t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])]) # t_N = 0

        # Main sampling loop.
        x_next = n / (1 - t_max)

        def denoise(net, x, t):
            Dx = net(x, t, c).to(x.dtype)
            return Dx

        for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])): # 0, ..., N-1

            x_cur = x_next

            t_hat = t_cur
            x_hat = x_cur

            # Euler step.
            d_cur = (x_hat - denoise(model, x_hat, t_hat)) / t_hat
            x_next = x_hat + (t_next - t_hat) * d_cur

            if i < num_steps - 1:
                d_prime = (x_next - denoise(model, x_next, t_next)) / t_next
                x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)
        
        return x_next
    
    def sample_edm_mf(self, model, class_idx=[207, 360, 387, 974, 88, 979, 417, 279], w=1.0, n=None,device="cuda"):

        model.eval()
        if not isinstance(class_idx, torch.Tensor):
            c = torch.tensor(class_idx, device=device)
        else:
            c = class_idx.to(device)
        
        c = build_edm_labels(c)
        if n is None:
            n = torch.randn(len(class_idx), self.in_channel, self.image_size, self.image_size, device=device)
        
        step_num = 100
        t_steps = torch.linspace(self.max_sigma, self.min_sigma, step_num + 1, device=device)
        z = n
        with torch.no_grad():
            for i in range(step_num):
                t = t_steps[i]
                dt = t_steps[i+1] - t

                t_tensor = torch.full((z.size(0),), t, device=device)  # batch-wise t

                velocity = model(z, t_tensor, t_tensor, c)
                z = z + dt * velocity
        
        return z
    
    def sample_two_step(self, model, class_idx=[207, 360, 387, 974, 88, 979, 417, 279], w=1.0, n=None,  device="cuda"):

        model.eval()
        if not isinstance(class_idx, torch.Tensor):
            c = torch.tensor(class_idx, device=device)
        else:
            c = class_idx.to(device)
        if n is None:
            n = torch.randn(len(class_idx), self.in_channel, self.image_size, self.image_size, device=device)
        
        t = torch.ones(c.shape[0], device=device)  
        r_mid = self.sample_logit_normal(self.p_mean, self.p_std, (c.shape[0],), device)
        x_mid = n - (t-r_mid).view(-1, 1, 1, 1) * model(n, t, r_mid, c)

        r_end = torch.zeros_like(t, device=device)
        x_end = x_mid - (r_mid).view(-1, 1, 1, 1) * model(x_mid, r_mid, r_end, c)

        x = x_end
        return x
    
    
    
    def sample_one_step_v(self, model, class_idx=[207, 360, 387, 974, 88, 979, 417, 279], n=None,device="cuda"):
        model.eval()
        if not isinstance(class_idx, torch.Tensor):
            c = torch.tensor(class_idx, device=device)
        else:
            c = class_idx.to(device)
        if n is None:
            n = torch.randn(len(class_idx), self.in_channel, self.image_size, self.image_size, device=device)
        t = torch.ones(c.shape[0], device=device)  
        
        v = self.v_model(n, t, None, c)
        delta = model(n, t, t, c)
        x = n - v + delta
        return x

    def sample_one_step_cfg(self, model, class_idx=[207, 360, 387, 974, 88, 979, 417, 279],w=1.0, n=None,device="cuda"):
        model.eval()
        if not isinstance(class_idx, torch.Tensor):
            c = torch.tensor(class_idx, device=device)
        else:
            c = class_idx.to(device)
        if n is None:
            n = torch.randn(len(class_idx), self.in_channel, self.image_size, self.image_size, device=device)
        t = torch.ones(c.shape[0], device=device)  
        r = torch.zeros(c.shape[0], device=device)
        uc = torch.ones_like(c, device=device)*1000
        v = model(n, t, r, c)
        u_uncond = model(n, t, r, uc)
        
        x = n - w * v - (1 - w) * u_uncond
        return x
    
    def sample_sit_cfg(self, model, class_idx=[207, 360, 387, 974, 88, 979, 417, 279],w=1.0, n=None,device="cuda"):

        # set up sit sampling
        transport = create_transport()
        sampler = Sampler(transport)
        ODE_sampling_method = "dopri5" #@param ["dopri5", "euler", "rk4"]
        atol = 1e-6
        rtol = 1e-3
        num_sampling_steps = 250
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
        forward_with_cfg_partial = partial(forward_with_cfg, model=model)
        with torch.no_grad():
            samples = sample_fn(n, forward_with_cfg_partial, **model_kwargs)[-1]

        return samples