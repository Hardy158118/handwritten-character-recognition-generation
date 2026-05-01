from __future__ import annotations

from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

from config import ExperimentConfig
from datasets.data_utils import normalize_dataset_config
from gradio_app.preprocess_canvas import preprocess_canvas_image
from inference.adversarial_demo import run_attack_demo
from inference.generate import generate_samples, load_diffusion_bundle
from inference.generate_cvae import generate_cvae_samples, load_cvae_model
from inference.predict import load_classifier_model, predict_single
from utils.label_maps import get_label_map


APP_CSS = r"""
:root {
  --neon-pink: #ff4ecd;
  --neon-blue: #3b82f6;
  --neon-cyan: #22d3ee;
  --neon-violet: #8b5cf6;
  --glass: rgba(255,255,255,0.12);
  --glass-border: rgba(255,255,255,0.24);
}
body, .gradio-container {
  background:
    radial-gradient(circle at top left, rgba(255,78,205,0.28), transparent 30%),
    radial-gradient(circle at top right, rgba(34,211,238,0.28), transparent 32%),
    linear-gradient(135deg, #09001f 0%, #0f172a 48%, #1e1b4b 100%) !important;
  color: #f8fafc !important;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
}
#hero {
  position: relative;
  overflow: hidden;
  border-radius: 28px;
  padding: 34px 34px;
  margin-bottom: 18px;
  background: linear-gradient(135deg, rgba(255,78,205,0.26), rgba(59,130,246,0.22), rgba(34,211,238,0.18));
  border: 1px solid var(--glass-border);
  box-shadow: 0 24px 80px rgba(0,0,0,0.42), inset 0 0 40px rgba(255,255,255,0.08);
}
#hero::before {
  content: "";
  position: absolute;
  inset: -80px;
  background: conic-gradient(from 180deg, transparent, rgba(255,255,255,0.24), transparent, rgba(34,211,238,0.22), transparent);
  animation: spinGlow 9s linear infinite;
}
#hero > * { position: relative; z-index: 1; }
#hero h1 {
  font-size: clamp(32px, 5vw, 58px);
  line-height: 1.04;
  margin: 0 0 10px 0;
  letter-spacing: -1.5px;
  background: linear-gradient(90deg, #fff, #f0abfc, #67e8f9, #fff);
  background-size: 240% auto;
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  animation: shine 4s linear infinite;
}
#hero p { font-size: 16px; color: rgba(248,250,252,0.86); margin: 0; }
@keyframes shine { to { background-position: 240% center; } }
@keyframes spinGlow { to { transform: rotate(360deg); } }
.gradio-container .tabs, .gradio-container .tabitem, .gradio-container .block, .gradio-container .panel {
  border-radius: 22px !important;
}
.gradio-container .tab-nav button {
  border-radius: 999px !important;
  margin: 4px !important;
  color: #e0f2fe !important;
  background: rgba(255,255,255,0.08) !important;
  border: 1px solid rgba(255,255,255,0.12) !important;
}
.gradio-container .tab-nav button.selected {
  background: linear-gradient(135deg, var(--neon-pink), var(--neon-blue), var(--neon-cyan)) !important;
  color: white !important;
  box-shadow: 0 12px 40px rgba(59,130,246,0.42) !important;
}
.gradio-container button.primary, .gradio-container button {
  border-radius: 18px !important;
  border: 0 !important;
  background: linear-gradient(135deg, #ff4ecd, #8b5cf6, #22d3ee) !important;
  color: white !important;
  font-weight: 800 !important;
  box-shadow: 0 14px 38px rgba(139,92,246,0.38) !important;
  transition: transform .18s ease, filter .18s ease, box-shadow .18s ease !important;
}
.gradio-container button:hover {
  transform: translateY(-2px) scale(1.01);
  filter: brightness(1.12);
  box-shadow: 0 18px 52px rgba(34,211,238,0.36) !important;
}
.card {
  background: rgba(15,23,42,0.62) !important;
  border: 1px solid rgba(255,255,255,0.16) !important;
  border-radius: 26px !important;
  box-shadow: 0 18px 60px rgba(0,0,0,0.30) !important;
  backdrop-filter: blur(16px);
  padding: 14px !important;
}
.gradio-container label, .gradio-container .label-wrap span {
  color: #dbeafe !important;
  font-weight: 700 !important;
}
textarea, input, select, .wrap, .container, .input-container, .output-class {
  border-radius: 18px !important;
}
.gradio-container textarea, .gradio-container input {
  background: rgba(2,6,23,0.55) !important;
  color: #f8fafc !important;
  border: 1px solid rgba(255,255,255,0.16) !important;
}
#status-note {
  color: rgba(226,232,240,0.82);
  font-size: 13px;
}
#pill-row span {
  display: inline-block;
  padding: 7px 12px;
  margin: 4px 5px 4px 0;
  border-radius: 999px;
  background: rgba(255,255,255,0.12);
  border: 1px solid rgba(255,255,255,0.18);
  color: #e0f2fe;
  font-weight: 700;
}
"""


def get_cfg_mean_std(cfg: ExperimentConfig) -> tuple[float, float]:
    if hasattr(cfg, 'get_normalize_stats'):
        return cfg.get_normalize_stats()
    mean = getattr(cfg, 'normalize_mean', 0.1307)
    std = getattr(cfg, 'normalize_std', 0.3081)
    return mean, std


class AppState:
    def __init__(self, cfg: ExperimentConfig):
        normalize_dataset_config(cfg)
        self.cfg = cfg
        self.device = cfg.resolve_device()
        self.label_map = get_label_map(cfg.dataset_name)
        self.classifier = None
        self.diffusion = None
        self.cvae = None

    def load_classifier(self):
        if self.classifier is None:
            ckpt = Path(self.cfg.classifier_checkpoint_dir) / self.cfg.classifier_checkpoint_name
            self.classifier = load_classifier_model(ckpt, num_classes=len(self.label_map), device=self.device)
        return self.classifier

    def load_diffusion(self):
        if self.diffusion is None:
            ckpt = Path(self.cfg.diffusion_checkpoint_dir) / self.cfg.diffusion_checkpoint_name
            _, self.diffusion = load_diffusion_bundle(
                ckpt,
                num_classes=len(self.label_map),
                timesteps=self.cfg.diffusion_steps,
                device=self.device,
                base_channels=self.cfg.diffusion_base_channels,
                time_dim=self.cfg.diffusion_time_dim,
                beta_start=self.cfg.diffusion_beta_start,
                beta_end=self.cfg.diffusion_beta_end,
            )
        return self.diffusion

    def load_cvae(self):
        if self.cvae is None:
            ckpt = Path(self.cfg.cvae_checkpoint_dir) / self.cfg.cvae_checkpoint_name
            self.cvae = load_cvae_model(
                ckpt,
                num_classes=len(self.label_map),
                device=self.device,
                latent_dim=self.cfg.cvae_latent_dim,
                base_channels=self.cfg.cvae_base_channels,
            )
        return self.cvae


def create_demo(cfg: ExperimentConfig):
    state = AppState(cfg)
    mean, std = get_cfg_mean_std(cfg)

    def recognize(sketch_input):
        try:
            model = state.load_classifier()
            arr = preprocess_canvas_image(sketch_input, image_size=cfg.image_size, mean=mean, std=std)
            x = torch.tensor(arr, dtype=torch.float32, device=state.device).unsqueeze(0)
            result = predict_single(model, x, cfg.dataset_name, topk=cfg.topk)
            lines = [
                f"✨ 预测结果：{result['predicted_character']}  ｜ label={result['predicted_label']}",
                '',
                'Top-K 概率：',
            ]
            for item in result['topk']:
                lines.append(f"  {item['character']} / {item['label']}：{item['probability']:.4f}")
            return "\n".join(lines)
        except Exception as e:
            return f'识别失败: {e}'

    def generate(label_choice: str, generator_type: str, diffusion_method: str, guidance_scale: float):
        try:
            classifier = state.load_classifier()
            label = int(label_choice.split(':')[0])

            if generator_type == 'Conv-CVAE':
                cvae = state.load_cvae()
                _, samples_np = generate_cvae_samples(cvae, labels=[label], save_path=Path(cfg.ui_output_dir) / 'ui_generated_cvae.png')
                model_name = 'Conv-CVAE'
            else:
                diffusion = state.load_diffusion()
                _, samples_np = generate_samples(
                    diffusion,
                    labels=[label],
                    method=diffusion_method.lower(),
                    ddim_steps=cfg.ddim_steps,
                    guidance_scale=guidance_scale,
                    save_path=Path(cfg.ui_output_dir) / 'ui_generated_diffusion.png',
                )
                model_name = f'Diffusion-{diffusion_method}'

            sample_28 = samples_np[0, 0]
            image = (sample_28 * 255).astype(np.uint8)
            pil = Image.fromarray(image).resize((320, 320), Image.Resampling.NEAREST)

            x_np = (samples_np[0] - mean) / std
            x = torch.tensor(x_np, dtype=torch.float32, device=state.device).unsqueeze(0)
            result = predict_single(classifier, x, cfg.dataset_name)
            text = (
                f"🚀 生成模型：{model_name}\n"
                f"🎯 生成目标：{state.label_map.id_to_char(label)}\n"
                f"🔍 CNN 验证预测：{result['predicted_character']}\n"
                f"📈 置信度：{result['topk'][0]['probability']:.4f}"
            )
            return pil, text
        except Exception as e:
            return None, f'生成失败: {e}'

    def attack_demo(image_input, true_label: str, method: str, eps: float, alpha: float, steps: int):
        try:
            model = state.load_classifier()
            arr = preprocess_canvas_image(image_input, image_size=cfg.image_size, mean=mean, std=std)
            x = torch.tensor(arr, dtype=torch.float32, device=state.device)
            label = int(true_label.split(':')[0])

            result = run_attack_demo(model, x, label, cfg.dataset_name, method.lower(), eps=eps, alpha=alpha, steps=steps)
            original = result['original'][0, 0].numpy()
            adv = result['adversarial'][0, 0].numpy()
            delta = adv - original

            original_img = Image.fromarray(np.uint8(np.clip((original * std + mean), 0, 1) * 255)).resize((300, 300), Image.Resampling.NEAREST)
            adv_img = Image.fromarray(np.uint8(np.clip((adv * std + mean), 0, 1) * 255)).resize((300, 300), Image.Resampling.NEAREST)
            delta_norm = (delta - delta.min()) / (delta.max() - delta.min() + 1e-8)
            delta_img = Image.fromarray(np.uint8(delta_norm * 255)).resize((300, 300), Image.Resampling.NEAREST)

            text = (
                f"⚡ 攻击方法：{method}\n"
                f"原始预测：{result['original_pred']['predicted_character']}\n"
                f"对抗预测：{result['adv_pred']['predicted_character']}\n"
                f"原始置信度：{result['original_pred']['topk'][0]['probability']:.4f}\n"
                f"对抗置信度：{result['adv_pred']['topk'][0]['probability']:.4f}"
            )
            return original_img, delta_img, adv_img, text
        except Exception as e:
            return None, None, None, f'攻击演示失败: {e}'

    label_choices = state.label_map.display_choices()
    theme = gr.themes.Soft(
        primary_hue='violet',
        secondary_hue='cyan',
        neutral_hue='slate',
        radius_size='lg',
    )

    with gr.Blocks(title='Handwritten Character AI Lab', theme=theme, css=APP_CSS) as demo:
        gr.HTML(
            f"""
            <div id="hero">
              <h1>Handwritten Character AI Lab</h1>
              <p>基于深度学习的交互式手写字符识别与生成系统 · CNN 分类 · Diffusion / CVAE 生成 · FGSM / PGD 对抗演示</p>
              <div id="pill-row" style="margin-top:16px;">
                <span>默认 GPU</span><span>{cfg.dataset_name}</span><span>{len(label_choices)} 类清洗标签</span><span>Gradio Demo</span>
              </div>
            </div>
            """
        )

        with gr.Tab('🖊️ 手写识别'):
            with gr.Row():
                with gr.Column(elem_classes=['card']):
                    gr.Markdown('### 写一个字符')
                    sketch = gr.Sketchpad(type='pil', label='在此手写字符', height=360)
                    recognize_btn = gr.Button('✨ 开始识别', variant='primary')
                with gr.Column(elem_classes=['card']):
                    gr.Markdown('### CNN 识别结果')
                    recognize_output = gr.Textbox(lines=10, label='预测输出')
                    gr.HTML('<div id="status-note">提示：网页端正式识别模型为 PyTorch CNN，NumPy MLP 仅用于原理复现。</div>')
            recognize_btn.click(recognize, inputs=[sketch], outputs=[recognize_output])

        with gr.Tab('🌈 条件生成'):
            with gr.Row():
                with gr.Column(elem_classes=['card']):
                    gr.Markdown('### 生成控制台')
                    label_choice = gr.Dropdown(choices=label_choices, value=label_choices[0], label='目标标签')
                    generator_type = gr.Radio(choices=['Diffusion', 'Conv-CVAE'], value='Diffusion', label='生成模型')
                    method_choice = gr.Radio(choices=['DDPM', 'DDIM'], value='DDIM', label='Diffusion 采样方法')
                    guidance_scale = gr.Slider(1.0, 6.0, value=cfg.diffusion_guidance_scale, step=0.1, label='Classifier-free Guidance Scale')
                    gen_btn = gr.Button('🚀 生成字符', variant='primary')
                with gr.Column(elem_classes=['card']):
                    gr.Markdown('### 生成结果')
                    gen_image = gr.Image(type='pil', label='生成图像', height=360, width=360)
                    gen_text = gr.Textbox(lines=6, label='分类器验证')
            gen_btn.click(generate, inputs=[label_choice, generator_type, method_choice, guidance_scale], outputs=[gen_image, gen_text])

        with gr.Tab('⚡ 对抗攻击演示'):
            with gr.Row():
                with gr.Column(elem_classes=['card']):
                    gr.Markdown('### 上传与攻击参数')
                    adv_input = gr.Image(type='pil', label='上传字符图像', sources=['upload'], height=300)
                    adv_label = gr.Dropdown(choices=label_choices, value=label_choices[0], label='真实标签')
                    adv_method = gr.Radio(choices=['FGSM', 'PGD'], value='FGSM', label='攻击方法')
                    eps = gr.Slider(0.01, 0.5, value=cfg.attack_eps, step=0.01, label='eps')
                    alpha = gr.Slider(0.005, 0.2, value=cfg.attack_alpha, step=0.005, label='alpha')
                    steps = gr.Slider(1, 30, value=cfg.attack_steps, step=1, label='steps')
                    adv_btn = gr.Button('⚡ 执行攻击', variant='primary')
                with gr.Column(elem_classes=['card']):
                    gr.Markdown('### 攻击可视化')
                    with gr.Row():
                        adv_original = gr.Image(type='pil', label='原图', height=300, width=300)
                        adv_delta = gr.Image(type='pil', label='扰动', height=300, width=300)
                        adv_output = gr.Image(type='pil', label='对抗图', height=300, width=300)
                    adv_text = gr.Textbox(lines=6, label='预测变化')
            adv_btn.click(
                attack_demo,
                inputs=[adv_input, adv_label, adv_method, eps, alpha, steps],
                outputs=[adv_original, adv_delta, adv_output, adv_text],
            )

    return demo
