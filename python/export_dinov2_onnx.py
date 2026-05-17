"""
Export DINOv2 ViT-B/14 pretrained checkpoint to ONNX.
Loads the .pth checkpoint directly — no external dinov2 package needed.
"""
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F


class DinoV2PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=14, in_chans=3, embed_dim=768):
        super().__init__()
        self.img_size = (img_size, img_size) if isinstance(img_size, int) else img_size
        self.patch_size = (patch_size, patch_size) if isinstance(patch_size, int) else patch_size
        self.grid_size = (self.img_size[0] // self.patch_size[0], self.img_size[1] // self.patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)  # (B, E, H', W')
        x = x.flatten(2).transpose(1, 2)  # (B, N, E)
        return x


class DinoV2Attention(nn.Module):
    def __init__(self, dim, num_heads=12, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


class DinoV2Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features * 4
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


class LayerScale(nn.Module):
    def __init__(self, dim, init_value=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_value * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class DinoV2Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = DinoV2Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = DinoV2Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio))
        self.ls2 = LayerScale(dim)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class DinoV2ViT(nn.Module):
    """ViT-B/14 matching DINOv2 architecture."""
    def __init__(self, img_size=224, patch_size=14, in_chans=3, embed_dim=768,
                 depth=12, num_heads=12, mlp_ratio=4.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = DinoV2PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches + 1, embed_dim))
        self.blocks = nn.ModuleList([
            DinoV2Block(embed_dim, num_heads, mlp_ratio) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)  # (B, N, E)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, 1+N, E)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x[:, 0]  # CLS token: (B, E)


def interpolate_pos_embed(pos_embed, new_grid_size, old_grid_size):
    """Interpolate position embeddings from old grid to new grid."""
    if new_grid_size == old_grid_size:
        return pos_embed
    old_num_patches = old_grid_size[0] * old_grid_size[1]
    new_num_patches = new_grid_size[0] * new_grid_size[1]
    cls_token = pos_embed[:, :1]  # (1, 1, E)
    patch_tokens = pos_embed[:, 1:]  # (1, old_N, E)
    E = patch_tokens.shape[-1]
    patch_tokens = patch_tokens.reshape(1, old_grid_size[0], old_grid_size[1], E).permute(0, 3, 1, 2)
    patch_tokens = F.interpolate(patch_tokens, size=new_grid_size, mode='bicubic', align_corners=False)
    patch_tokens = patch_tokens.permute(0, 2, 3, 1).reshape(1, new_num_patches, E)
    return torch.cat([cls_token, patch_tokens], dim=1)


def load_pretrained(checkpoint_path: str, device='cpu', target_img_size=224):
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # The checkpoint may have various key structures
    if isinstance(checkpoint, dict):
        if 'teacher' in checkpoint:
            state_dict = checkpoint['teacher']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    # Strip 'backbone.' or 'module.' prefixes if present
    new_sd = {}
    for k, v in state_dict.items():
        k = k.replace('backbone.', '').replace('module.', '')
        new_sd[k] = v

    # Detect checkpoint resolution from pos_embed shape
    ckpt_pos_embed = new_sd.get('pos_embed')
    if ckpt_pos_embed is not None:
        n_tokens = ckpt_pos_embed.shape[1] - 1
        ckpt_grid = int(n_tokens ** 0.5)
        ckpt_img_size = ckpt_grid * 14
        print(f"Checkpoint image size: {ckpt_img_size}x{ckpt_img_size} (grid: {ckpt_grid}x{ckpt_grid})")
    else:
        ckpt_grid, ckpt_img_size = 37, 518

    target_grid = target_img_size // 14
    model = DinoV2ViT(img_size=target_img_size)

    # Interpolate position embeddings if sizes differ
    if ckpt_pos_embed is not None and target_grid != ckpt_grid:
        print(f"Interpolating pos_embed from {ckpt_grid}x{ckpt_grid} to {target_grid}x{target_grid}")
        new_sd['pos_embed'] = interpolate_pos_embed(ckpt_pos_embed, (target_grid, target_grid), (ckpt_grid, ckpt_grid))

    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    if missing:
        print(f"Missing keys ({len(missing)}): {missing[:5]}...")
    if unexpected:
        print(f"Unexpected keys ({len(unexpected)}): {unexpected[:5]}...")

    return model


def export_onnx(model, output_path, image_size=224, opset=17):
    device = next(model.parameters()).device
    model.eval()
    dummy = torch.randn(1, 3, image_size, image_size, device=device)

    torch.onnx.export(
        model, dummy, output_path,
        input_names=['input'],
        output_names=['features'],
        dynamic_axes={'input': {0: 'batch'}, 'features': {0: 'batch'}},
        opset_version=opset,
    )
    print(f"ONNX model saved to {output_path}")

    import onnx
    onnx.checker.check_model(output_path)
    print("ONNX model check passed.")

    # Verify shapes
    loaded = onnx.load(output_path)
    input_shape = [d.dim_value for d in loaded.graph.input[0].type.tensor_type.shape.dim]
    output_shape = [d.dim_value for d in loaded.graph.output[0].type.tensor_type.shape.dim]
    print(f"Input shape:  {input_shape}")
    print(f"Output shape: {output_shape}")


def main():
    parser = argparse.ArgumentParser(description='Export DINOv2 ViT-B/14 to ONNX')
    parser.add_argument('--checkpoint', required=True, help='Path to .pth checkpoint')
    parser.add_argument('--output', default='./models/dinov2_vitb14.onnx')
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--opset', type=int, default=17)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading checkpoint: {args.checkpoint}")
    model = load_pretrained(args.checkpoint, device=device, target_img_size=args.image_size)
    model.to(device)
    model.eval()

    # Test forward pass
    test_input = torch.randn(1, 3, args.image_size, args.image_size, device=device)
    with torch.no_grad():
        output = model(test_input)
    print(f"Test forward pass: input {test_input.shape} -> output {output.shape}")

    export_onnx(model, args.output, args.image_size, args.opset)


if __name__ == '__main__':
    main()
