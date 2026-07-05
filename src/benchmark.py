import onnxruntime as ort
import numpy as np
import time
import cv2

def benchmark(onnx_path: str, n_runs: int = 100):
    session = ort.InferenceSession(
        onnx_path,
        providers=["CPUExecutionProvider"]   # simulate edge
    )

    input_name = session.get_inputs()[0].name
    dummy_input = np.random.rand(1, 3, 640, 640).astype(np.float32)

    # Warmup
    for _ in range(10):
        session.run(None, {input_name: dummy_input})

    # Benchmark
    latencies = []
    for _ in range(n_runs):
        start = time.perf_counter()
        session.run(None, {input_name: dummy_input})
        latencies.append((time.perf_counter() - start) * 1000)

    avg = np.mean(latencies)
    p95 = np.percentile(latencies, 95)
    p99 = np.percentile(latencies, 99)

    print(f"\n--- Edge-Simulated Inference Benchmark (CPU) ---")
    print(f"Runs:       {n_runs}")
    print(f"Avg:        {avg:.2f} ms")
    print(f"P95:        {p95:.2f} ms")
    print(f"P99:        {p99:.2f} ms")
    print(f"Throughput: {1000/avg:.1f} FPS")

    return {"avg_ms": avg, "p95_ms": p95, "p99_ms": p99}

if __name__ == "__main__":
    benchmark("models/training/defectsense_v1/weights/best.onnx")