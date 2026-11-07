from time import time
import torch
import wandb

class RunningLogger:
    def __init__(self):
        self.log_steps = 0
        self.train_steps = 0
        self.running_loss_dict = {
            "loss": 0.0,
            "mf_loss": 0.0,
            "kl_loss": 0.0,
            "loss_rt": 0.0,
        }
        self.grad_norms = []
        self.start_time = time()
    
    def log_loss(self, loss_dict):
        for key, value in loss_dict.items():
            if value is not None:
                self.running_loss_dict[key] += value.item() 
        self.log_steps += 1
    
    def log_grad_norm(self, grad_norms):
        self.grad_norms.extend(grad_norms)
    
    def log(self, logger, log_dict):
        output_dict = {}

        # averaging the loss
        for key, value in self.running_loss_dict.items():
            if value != 0.0:
                output_dict[key] = value / self.log_steps
        
        # logging the loss in text format
        steps_per_sec = self.log_steps / (time() - self.start_time)
        log_dict["steps_per_sec"] = steps_per_sec

        output_text = f"(Step={self.train_steps:07d}), Epoch={log_dict['epoch']}, Train Steps/Sec: {steps_per_sec:.2f}"
        for key, value in output_dict.items():
            output_text += f", {key}: {value:.8f}"
        logger.info(output_text)

        # process the grad norm
        grad_norms = torch.cat(self.grad_norms)
        grad_norms = torch.nan_to_num(grad_norms,
                                                nan=torch.e ** (-18),
                                                posinf=torch.e ** (-16),
                                                neginf=torch.e ** (-14))
        grad_norms_log = torch.log(grad_norms + torch.e ** (-20))
        log_dict["grad_norms"] = wandb.Histogram(grad_norms.cpu().numpy())
        log_dict["grad_norms_log"] = wandb.Histogram(grad_norms_log.cpu().numpy())
        # get the min max mean std of the grad norm
        log_dict["grad_norms_log_min"] = grad_norms_log.min().cpu().numpy()
        log_dict["grad_norms_log_max"] = grad_norms_log.max().cpu().numpy()
        log_dict["grad_norms_log_mean"] = grad_norms_log.mean().cpu().numpy()
        log_dict["grad_norms_log_std"] = grad_norms_log.std().cpu().numpy()

        return log_dict | output_dict

    def reset(self):
        self.log_steps = 0
        self.running_loss_dict = {
            "loss": 0.0,
            "mf_loss": 0.0,
            "kl_loss": 0.0,
            "loss_rt": 0.0,
        }
        self.grad_norms = []
        self.start_time = time()
