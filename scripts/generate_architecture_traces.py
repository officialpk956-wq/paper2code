"""Execute trusted reference architectures on synthetic CPU tensors; never execute MDX code.

Regenerate with python scripts/generate_architecture_traces.py. No downloads or weights.
"""
import json
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


def lenet():
    return nn.Sequential(nn.Conv2d(1, 6, 5), nn.Tanh(), nn.AvgPool2d(2),
                         nn.Conv2d(6, 16, 5), nn.Tanh(), nn.AvgPool2d(2),
                         nn.Flatten(), nn.Linear(400, 120), nn.Tanh(),
                         nn.Linear(120, 84), nn.Tanh(), nn.Linear(84, 10))


def vgg(depths):
    layers = []
    incoming = 3
    for width, depth in zip((64, 128, 256, 512, 512), depths):
        for _ in range(depth):
            layers.extend([nn.Conv2d(incoming, width, 3, padding=1), nn.ReLU()])
            incoming = width
        layers.append(nn.MaxPool2d(2))
    layers.extend([nn.Flatten(), nn.Linear(512 * 7 * 7, 4096), nn.ReLU(),
                   nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, 1000)])
    return nn.Sequential(*layers)


def transformer():
    return nn.Sequential(*[nn.TransformerEncoderLayer(512, 8, 2048, dropout=0,
                                                        batch_first=True) for _ in range(6)])


def trace(model, shape, variant):
    stages = []
    x = torch.zeros(shape)
    model.eval()
    with torch.inference_mode():
        for index, layer in enumerate(model):
            before = list(x.shape)
            x = layer(x)
            stages.append({'name': f'{index + 1}. {type(layer).__name__}', 'input': before,
                           'output': list(x.shape), 'parameters': sum(p.numel() for p in layer.parameters())})
    assert torch.isfinite(x).all().item()
    assert sum(s['parameters'] for s in stages) == sum(p.numel() for p in model.parameters())
    return {'variant': variant, 'input': list(shape), 'output': list(x.shape), 'stages': stages,
            'parameters': sum(p.numel() for p in model.parameters())}


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    models = [('lenet-5', lenet, (1, 1, 32, 32), 'LeNet-5 educational implementation (dense C3, ordinary average pooling)'),
              ('vgg16', lambda: vgg((2, 2, 3, 3, 3)), (1, 3, 224, 224), 'VGG-16, 1000 classes'),
              ('vgg19', lambda: vgg((2, 2, 4, 4, 4)), (1, 3, 224, 224), 'VGG-19, 1000 classes'),
              ('transformer', transformer, (1, 8, 512), 'Transformer encoder only, six layers, embedded input')]
    result = {}
    for slug, factory, shape, variant in models:
        result[slug] = trace(factory(), shape, variant)
        print(f'{slug}: {result[slug]["output"]}, {result[slug]["parameters"]} parameters')
    target = ROOT / 'src/data/content/executedArchitectureTraces.json'
    target.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
