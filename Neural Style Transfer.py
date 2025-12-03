import torchvision.models as models


class StyleTransfer:
    def __init__(self):
        # Load VGG19 features only (no classification head)
        self.vgg = models.vgg19(pretrained=True).features

        # Freeze parameters (we don't train the model, we train the IMAGE)
        for param in self.vgg.parameters():
            param.requires_grad = False

    def get_features(self, image, layers):
        # Extract features from specific layers of VGG19
        features = {}
        x = image
        for name, layer in self.vgg._modules.items():
            x = layer(x)
            if name in layers:
                features[name] = x
        return features