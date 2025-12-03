import torch
import torch.nn as nn


# --- 1. The Generator Network ---
class Generator(nn.Module):
    # Goal: Takes random noise (latent vector) -> Generates a fake image
    def __init__(self, noise_dim=100, img_channels=3):
        super(Generator, self).__init__()
        self.gen = nn.Sequential(
            # Input: N x noise_dim x 1 x 1
            self._block(noise_dim, 256, 4, 1, 0),  # 4x4
            self._block(256, 128, 4, 2, 1),  # 8x8
            self._block(128, 64, 4, 2, 1),  # 16x16
            # Output: N x img_channels x 32 x 32 (Example size)
            nn.ConvTranspose2d(64, img_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),  # Tanh is standard for GAN generator output (-1 to 1)
        )

    def _block(self, in_channels, out_channels, kernel_size, stride, padding):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.gen(x)


# --- 2. The Discriminator Network ---
class Discriminator(nn.Module):
    # Goal: Takes an image -> Classification (Real=1 vs Fake=0)
    def __init__(self, img_channels=3):
        super(Discriminator, self).__init__()
        self.disc = nn.Sequential(
            nn.Conv2d(img_channels, 64, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 1, kernel_size=4, stride=2, padding=0),  # 1x1 (Single value output)
            nn.Sigmoid(),  # Output probability between 0 and 1
        )

    def forward(self, x):
        return self.disc(x)


# Example usage to test the architecture
if __name__ == "__main__":
    noise_dim = 100
    # Simulate a batch of 5 random noise vectors
    test_noise = torch.randn((5, noise_dim, 1, 1))

    gen = Generator(noise_dim)
    disc = Discriminator()

    fake_images = gen(test_noise)
    prediction = disc(fake_images)

    print(f"Fake Image Shape: {fake_images.shape}")  # Should be [5, 3, 32, 32]
    print(f"Discriminator Output Shape: {prediction.shape}")  # Should be [5, 1, 1, 1]