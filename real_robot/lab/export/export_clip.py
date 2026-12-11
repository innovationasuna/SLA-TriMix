"""CLIP ViT-B/32 图像编码器导出 ONNX（输入 1×3×224×224，已按 CLIP 均值方差归一化；输出 512 维），物体库"看图认物"用。
用法：python export_clip.py <输出目录>（用 openai clip 包，权重在 ~/.cache/clip）"""
import sys, os, torch, clip
out = sys.argv[1]
model, _ = clip.load("ViT-B/32", device="cpu"); model = model.float().eval()
class Enc(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.v = m.visual
    def forward(s, x): return s.v(x)
dst = os.path.join(out, "clip_vitb32_image.onnx")
torch.onnx.export(Enc(model), torch.randn(1, 3, 224, 224), dst, input_names=["image"], output_names=["feat"], opset_version=17, dynamo=False)
print("saved", dst, os.path.getsize(dst) // 1024, "KB")
