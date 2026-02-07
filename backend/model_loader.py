import torch
from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler, AutoencoderKL

def load_anime_model():
    """
    Loads Animagine XL V3.1 with optimizations for VRAM and speed.
    """
    model_id = "cagliostrolab/animagine-xl-3.1"
    vae_id = "madebyollin/sdxl-vae-fp16-fix"
    
    print(f"🚀 Loading model: {model_id}...")
    
    # Load VAE with FP16 precision
    vae = AutoencoderKL.from_pretrained(vae_id, torch_dtype=torch.float16)
    
    # Load pipeline without variant='fp16' to avoid common download errors
    # but still use torch_dtype=torch.float16 for speed and memory efficiency.
    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_id, 
        vae=vae,
        torch_dtype=torch.float16, 
        use_safetensors=True
    )
    
    # Use Euler Ancestral Discrete Scheduler
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    
    # Device setup
    pipe.to("cuda")
    
    # Memory Optimizations
    pipe.enable_model_cpu_offload() 
    pipe.enable_vae_slicing()      
    
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception as e:
        print(f"⚠️ xformers not enabled: {e}")
        
    print("✅ Model loaded successfully!")
    return pipe

def generate_image(pipe, prompt, negative_prompt, width=1024, height=1024, steps=28, guidance_scale=7.0):
    """
    Generates an image with quality-enhancing tags.
    """
    # Quality Tags for Animagine XL V3.1
    full_prompt = f"{prompt}, masterpiece, best quality, very aesthetic, ultra-detailed"
    full_negative = f"{negative_prompt}, low quality, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry"
    
    image = pipe(
        prompt=full_prompt,
        negative_prompt=full_negative,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
    ).images[0]
    
    return image
