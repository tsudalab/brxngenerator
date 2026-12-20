"""CPU minibatch updates specialized for binary FM inputs."""
import math
import torch


def binary_prediction(x, factors, linear, bias):
    # For binary x, x**2 == x. Fold the self-interaction into the linear term.
    projected = x @ factors
    weights = linear - 0.5 * factors.square().sum(1, keepdim=True)
    prediction = x @ weights + 0.5 * projected.square().sum(1, keepdim=True) + bias
    return prediction, projected


def binary_gradient(x, target, factors, linear, bias):
    prediction, projected = binary_prediction(x, factors, linear, bias)
    residual = (prediction - target) * (2.0 / len(x))
    dw = x.T @ residual
    dv = x.T @ (residual * projected) - factors * dw
    return torch.cat((dv.flatten(), dw.flatten(), residual.sum().view(1)))


class BinaryAdam:
    """Pack the FM parameters so Adam can update them in one operation per batch."""

    def __init__(self, model, lr, weight_decay):
        self.lr = lr
        self.decay = weight_decay
        self.params = torch.cat([p.detach().flatten() for p in
                                 (model.factor_matrix, model.lin.weight, model.lin.bias)])
        n = model.factor_matrix.numel()
        self.views = (self.params[:n].view_as(model.factor_matrix),
                      self.params[n:-1].view(-1, 1), self.params[-1:])
        self.first = torch.zeros_like(self.params)
        self.second = torch.zeros_like(self.params)
        self.step = 0

    def update(self, x, target):
        grad = binary_gradient(x, target, *self.views)
        grad.add_(self.params, alpha=self.decay)
        self.step += 1
        self.first.lerp_(grad, 0.1)
        self.second.mul_(0.999).addcmul_(grad, grad, value=0.001)
        denom = self.second.sqrt().div_(math.sqrt(1 - 0.999**self.step)).add_(1e-8)
        self.params.addcdiv_(self.first, denom, value=-self.lr / (1 - 0.9**self.step))

    def predict(self, x):
        return binary_prediction(x, *self.views)[0]

    def state_dict(self):
        factors, linear, bias = self.views
        return {"factor_matrix": factors.clone(), "lin.weight": linear.T.clone(),
                "lin.bias": bias.clone()}
