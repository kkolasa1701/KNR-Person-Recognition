import argparse
import numpy as np
import torch
import onnx
import onnxruntime as ort

import config
from model_adapter import FallbackGridNet, ModelAdapter


def build_model() -> torch.nn.Module:
    # from model import HubertNet
    # return ModelAdapter(HubertNet())
    return ModelAdapter(FallbackGridNet(pretrained=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="best_model.pt")
    parser.add_argument("--out", default="person_detector.onnx")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    model = build_model()
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    dummy_input = torch.rand(1, 3, config.IMG_HEIGHT, config.IMG_WIDTH, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        args.out,
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )

    onnx_model = onnx.load(args.out)
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        torch_out = model(dummy_input).numpy()

    session = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    ort_out = session.run(["output"], {"input": dummy_input.numpy()})[0]

    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    print(f"OK! Wyeksportowano {args.out} | kształt wyjścia: {ort_out.shape} | max_diff={max_diff:.2e}")
    if not np.allclose(torch_out, ort_out, atol=1e-4):
        print("UWAGA: różnica numeryczna przekracza 1e-4 — sprawdź warstwy w modelu.")


if __name__ == "__main__":
    main()