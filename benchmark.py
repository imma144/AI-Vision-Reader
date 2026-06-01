import time
import torch
import psutil
from model import ImmaPureCCTVNet
import os


def benchmark_model(model_path=None, num_classes=7, num_trials=100):
    print("""
    ===============================================================
    ImmaPureCCTVNet - Official Benchmark
    ===============================================================
    """)

    model = ImmaPureCCTVNet(num_classes=num_classes)

    if not model_path:
        for candidate in ["imma_model.pt", "imma_model.pth"]:
            if os.path.exists(candidate):
                model_path = candidate
                break

    if model_path and os.path.exists(model_path):
        try:
            model.load_state_dict(torch.load(model_path, map_location='cpu'))
            print(f"Loaded model from {model_path}")
        except:
            print("Could not load checkpoint, using random weights for benchmark")
    else:
        print("No checkpoint provided, using random weights for benchmark")

    model.eval()
    device = torch.device("cpu")
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_size_mb = total_params * 4 / (1024 ** 2)
    print("\nModel Statistics:")
    print(f"  Total Parameters:     {total_params:,}")
    print(f"  Trainable Parameters: {trainable_params:,}")
    print(f"  Model Size:           {model_size_mb:.4f} MB")

    dummy_input = torch.randn(1, 3, 224, 224).to(device)

    with torch.no_grad():
        _ = model(dummy_input)

    print("\nInference Speed Benchmark (CPU):")
    start_time = time.time()
    with torch.no_grad():
        for _ in range(num_trials):
            _ = model(dummy_input)
    end_time = time.time()

    total_time = end_time - start_time
    avg_inference_time = total_time / num_trials * 1000
    fps = 1000 / avg_inference_time
    print(f"  Total Time for {num_trials} trials: {total_time:.4f} sec")
    print(f"  Avg Time per Frame:    {avg_inference_time:.2f} ms/frame")
    print(f"  Throughput:            {fps:.2f} FPS")

    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    mem_mb = mem_info.rss / (1024 ** 2)
    print("\nMemory Usage:")
    print(f"  RSS: {mem_mb:.2f} MB")

    print("\n" + "="*60)
    print("Benchmark Complete!")
    print("="*60)
    return {
        "total_params": total_params,
        "model_size_mb": model_size_mb,
        "avg_inference_ms": avg_inference_time,
        "fps": fps,
        "memory_mb": mem_mb
    }


if __name__ == "__main__":
    benchmark_model(num_trials=100)
