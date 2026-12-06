import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, norm_fn=None):
        super().__init__()

        norm_fn = nn.BatchNorm2d if norm_fn is None else norm_fn

        self.conv_a = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn_a = norm_fn(out_ch)
        self.act = nn.ReLU(inplace=True)

        self.conv_b = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn_b = norm_fn(out_ch)

        self.shortcut = None
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                norm_fn(out_ch)
            )

    def forward(self, x):
        res = x

        y = self.conv_a(x)
        y = self.bn_a(y)
        y = self.act(y)

        y = self.conv_b(y)
        y = self.bn_b(y)

        if self.shortcut is not None:
            res = self.shortcut(x)

        y = y + res
        return self.act(y)


class ResNet(nn.Module):
    def __init__(self, block, blocks_per_stage, num_classes=100, norm_fn=None):
        super().__init__()

        norm_fn = nn.BatchNorm2d if norm_fn is None else norm_fn
        self._norm = norm_fn

        self.curr_ch = 64

        self.stem = nn.Sequential(
            nn.Conv2d(3, self.curr_ch, 7, stride=2, padding=3, bias=False),
            norm_fn(self.curr_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1)
        )

        self.stage1 = self._build_stage(block, 64, blocks_per_stage[0], stride=1)
        self.stage2 = self._build_stage(block, 128, blocks_per_stage[1], stride=2)
        self.stage3 = self._build_stage(block, 256, blocks_per_stage[2], stride=2)
        self.stage4 = self._build_stage(block, 512, blocks_per_stage[3], stride=2)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def _build_stage(self, block, out_ch, num_units, stride):
        layers = [block(self.curr_ch, out_ch, stride, self._norm)]
        self.curr_ch = out_ch

        for _ in range(num_units - 1):
            layers.append(block(self.curr_ch, out_ch, 1, self._norm))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)

        for stage in (self.stage1, self.stage2, self.stage3, self.stage4):
            x = stage(x)

        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def resnet18(num_classes=100, norm_layer=None):
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, norm_fn=norm_layer)


class NoNorm(nn.Module):
    def __init__(self, num_features):
        super().__init__()

    def forward(self, x):
        return x


class CustomBatchNorm2d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()

        self.eps = eps
        self.momentum = momentum

        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))

        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x):
        if self.training:
            mean = x.mean(dim=(0, 2, 3))
            var = x.var(dim=(0, 2, 3), unbiased=False)
            var_unbiased = x.var(dim=(0, 2, 3), unbiased=True)

            with torch.no_grad():
                self.running_mean.mul_(1 - self.momentum).add_(self.momentum * mean)
                self.running_var.mul_(1 - self.momentum).add_(self.momentum * var_unbiased)

            x_hat = (x - mean.view(1, -1, 1, 1)) / torch.sqrt(var.view(1, -1, 1, 1) + self.eps)
        else:
            x_hat = (x - self.running_mean.view(1, -1, 1, 1)) / \
                    torch.sqrt(self.running_var.view(1, -1, 1, 1) + self.eps)

        return x_hat * self.gamma.view(1, -1, 1, 1) + self.beta.view(1, -1, 1, 1)


class CustomBatchInstanceNorm2d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()

        self.eps = eps
        self.momentum = momentum

        self.mix = nn.Parameter(torch.full((1, num_features, 1, 1), 0.5))
        self.gamma = nn.Parameter(torch.ones(1, num_features, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, num_features, 1, 1))

        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x):
        inst_mean = x.mean(dim=(2, 3), keepdim=True)
        inst_var = x.var(dim=(2, 3), unbiased=False, keepdim=True)
        x_inst = (x - inst_mean) / torch.sqrt(inst_var + self.eps)

        if self.training:
            batch_mean = x.mean(dim=(0, 2, 3))
            batch_var = x.var(dim=(0, 2, 3), unbiased=False)
            var_unbiased = x.var(dim=(0, 2, 3), unbiased=True)

            with torch.no_grad():
                self.running_mean.mul_(1 - self.momentum).add_(self.momentum * batch_mean)
                self.running_var.mul_(1 - self.momentum).add_(self.momentum * var_unbiased)

            x_batch = (x - batch_mean.view(1, -1, 1, 1)) / \
                      torch.sqrt(batch_var.view(1, -1, 1, 1) + self.eps)
        else:
            x_batch = (x - self.running_mean.view(1, -1, 1, 1)) / \
                      torch.sqrt(self.running_var.view(1, -1, 1, 1) + self.eps)

        alpha = torch.sigmoid(self.mix)
        x_out = alpha * x_batch + (1 - alpha) * x_inst

        return x_out * self.gamma + self.beta


class CustomInstanceNorm2d(nn.Module):
    def __init__(self, num_features, eps=1e-5):
        super().__init__()

        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        mean = x.mean(dim=(2, 3), keepdim=True)
        var = x.var(dim=(2, 3), unbiased=False, keepdim=True)

        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return x_hat * self.gamma.view(1, -1, 1, 1) + self.beta.view(1, -1, 1, 1)


class CustomLayerNorm(nn.Module):
    def __init__(self, num_features, eps=1e-5):
        super().__init__()

        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        var = x.var(dim=(1, 2, 3), unbiased=False, keepdim=True)

        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return x_hat * self.gamma.view(1, -1, 1, 1) + self.beta.view(1, -1, 1, 1)


class CustomGroupNorm(nn.Module):
    def __init__(self, num_features, num_groups=32, eps=1e-5):
        super().__init__()

        assert num_features % num_groups == 0

        self.groups = num_groups
        self.eps = eps

        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        n, c, h, w = x.shape
        g = self.groups

        x = x.view(n, g, c // g, h, w)

        mean = x.mean(dim=(2, 3, 4), keepdim=True)
        var = x.var(dim=(2, 3, 4), unbiased=False, keepdim=True)

        x = (x - mean) / torch.sqrt(var + self.eps)
        x = x.view(n, c, h, w)

        return x * self.gamma.view(1, -1, 1, 1) + self.beta.view(1, -1, 1, 1)