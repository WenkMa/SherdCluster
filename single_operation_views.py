"""Exactly one random/geometric operation per augmented view.

All operation parameters are sampled for every image before selecting views,
so shared views use identical random draws across all seven configurations.
Original, rotation, crop and reflection are always derived from the same input.
"""
import math
import torch
from torchvision import transforms
from torchvision.transforms import functional as TF
from global_sides_transforms import WhiteRGB, FitWhiteSquare, tensor_normalization

VIEW_NAMES = {
    'r': ('original', 'rotation'),
    'c': ('original', 'crop'),
    'f': ('original', 'flip'),
    'rc': ('original', 'rotation', 'crop'),
    'rf': ('original', 'rotation', 'flip'),
    'cf': ('original', 'crop', 'flip'),
    'rcf': ('original', 'rotation', 'crop', 'flip'),
}


class SingleOperationViews:
    def __init__(self, size=320, configuration='rc', rotation_degrees=90.,
                 crop_min=.5, flip_axis='random'):
        if configuration not in VIEW_NAMES or not 0 < crop_min <= 1:
            raise ValueError('Invalid view configuration or crop fraction')
        if not 0 <= rotation_degrees <= 180 or flip_axis not in ('horizontal','vertical','random'):
            raise ValueError('Invalid rotation or reflection')
        self.names = VIEW_NAMES[configuration]
        self.rotation_degrees = rotation_degrees
        self.crop_min = crop_min
        self.flip_axis = flip_axis
        self.finish = transforms.Compose([FitWhiteSquare(size), tensor_normalization()])

    def sample_parameters(self, image):
        width, height = image.size
        draws = torch.rand(6).tolist()
        angle = (2 * draws[0] - 1) * self.rotation_degrees
        cw = min(width, max(1, math.ceil(width * (self.crop_min + (1-self.crop_min)*draws[1]))))
        ch = min(height, max(1, math.ceil(height * (self.crop_min + (1-self.crop_min)*draws[2]))))
        left = min(width-cw, int(draws[3] * (width-cw+1)))
        top = min(height-ch, int(draws[4] * (height-ch+1)))
        axis = ('horizontal' if draws[5] < .5 else 'vertical') if self.flip_axis == 'random' else self.flip_axis
        return dict(angle=angle, crop=(top,left,ch,cw), flip_axis=axis)

    def images(self, image):
        original = WhiteRGB()(image)
        params = self.sample_parameters(original)
        result = []
        for name in self.names:
            if name == 'original':
                view = original
            elif name == 'rotation':
                view = TF.rotate(original, params['angle'],
                    interpolation=transforms.InterpolationMode.BILINEAR,
                    expand=True, fill=(255,255,255))
            elif name == 'crop':
                view = TF.crop(original, *params['crop'])
            else:
                view = TF.hflip(original) if params['flip_axis'] == 'horizontal' else TF.vflip(original)
            result.append(view)
        return result, params

    def __call__(self, image):
        images, _ = self.images(image)
        return torch.stack([self.finish(view) for view in images])
