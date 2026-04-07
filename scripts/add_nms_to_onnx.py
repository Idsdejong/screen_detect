"""Append EfficientNMS_TRT plugin to a YOLO ONNX model.

Transforms raw YOLO output [1, 84, N] into 4 NMS output tensors:
  - num_detections [1, 1]
  - detection_boxes [1, max_det, 4]
  - detection_scores [1, max_det]
  - detection_classes [1, max_det]

Usage:
    pip install onnx onnx-graphsurgeon
    python add_nms_to_onnx.py --input model.onnx --output model_nms.onnx
"""
import argparse
import numpy as np

import onnx
import onnx_graphsurgeon as gs


def add_efficient_nms(
    input_path: str,
    output_path: str,
    max_detections: int = 100,
    score_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    num_classes: int = 80,
):
    graph = gs.import_onnx(onnx.load(input_path))
    graph.toposort()

    # Find the single output tensor — raw YOLO: [1, 84, N] or [1, N, 84]
    assert len(graph.outputs) == 1, f"Expected 1 output, got {len(graph.outputs)}"
    raw_output = graph.outputs[0]
    shape = raw_output.shape
    print(f"Raw output shape: {shape}")

    # Determine layout and candidate count
    # YOLO standard: [1, (4+num_classes), num_candidates]
    if shape[1] == 4 + num_classes:
        num_candidates = shape[2]
        needs_transpose = True
    elif shape[2] == 4 + num_classes:
        num_candidates = shape[1]
        needs_transpose = False
    else:
        # Try to infer: smaller dim is features
        if isinstance(shape[1], int) and isinstance(shape[2], int):
            if shape[1] < shape[2]:
                num_candidates = shape[2]
                num_classes = shape[1] - 4
                needs_transpose = True
            else:
                num_candidates = shape[1]
                num_classes = shape[2] - 4
                needs_transpose = False
        else:
            raise ValueError(f"Cannot determine layout from shape {shape}")

    print(f"Candidates: {num_candidates}, Classes: {num_classes}, Transpose: {needs_transpose}")

    # If [1, features, candidates], transpose to [1, candidates, features]
    if needs_transpose:
        transpose_out = gs.Variable(
            name="transposed",
            dtype=np.float32,
            shape=[1, num_candidates, 4 + num_classes],
        )
        transpose_node = gs.Node(
            op="Transpose",
            name="nms_transpose",
            inputs=[raw_output],
            outputs=[transpose_out],
            attrs={"perm": [0, 2, 1]},
        )
        graph.nodes.append(transpose_node)
        current = transpose_out
    else:
        current = raw_output

    # Slice boxes: [1, N, :4]
    boxes_out = gs.Variable(name="boxes_slice", dtype=np.float32, shape=[1, num_candidates, 4])
    boxes_slice = gs.Node(
        op="Slice",
        name="nms_slice_boxes",
        inputs=[
            current,
            gs.Constant(name="boxes_start", values=np.array([0], dtype=np.int64)),
            gs.Constant(name="boxes_end", values=np.array([4], dtype=np.int64)),
            gs.Constant(name="boxes_axes", values=np.array([2], dtype=np.int64)),
        ],
        outputs=[boxes_out],
    )
    graph.nodes.append(boxes_slice)

    # Slice scores: [1, N, 4:]
    scores_out = gs.Variable(name="scores_slice", dtype=np.float32, shape=[1, num_candidates, num_classes])
    scores_slice = gs.Node(
        op="Slice",
        name="nms_slice_scores",
        inputs=[
            current,
            gs.Constant(name="scores_start", values=np.array([4], dtype=np.int64)),
            gs.Constant(name="scores_end", values=np.array([4 + num_classes], dtype=np.int64)),
            gs.Constant(name="scores_axes", values=np.array([2], dtype=np.int64)),
        ],
        outputs=[scores_out],
    )
    graph.nodes.append(scores_slice)

    # EfficientNMS_TRT plugin outputs
    num_det = gs.Variable(name="num_detections", dtype=np.int32, shape=[1, 1])
    det_boxes = gs.Variable(name="detection_boxes", dtype=np.float32, shape=[1, max_detections, 4])
    det_scores = gs.Variable(name="detection_scores", dtype=np.float32, shape=[1, max_detections])
    det_classes = gs.Variable(name="detection_classes", dtype=np.int32, shape=[1, max_detections])

    nms_node = gs.Node(
        op="EfficientNMS_TRT",
        name="efficient_nms",
        inputs=[boxes_out, scores_out],
        outputs=[num_det, det_boxes, det_scores, det_classes],
        attrs={
            "plugin_version": "1",
            "background_class": -1,
            "max_output_boxes": max_detections,
            "score_threshold": score_threshold,
            "iou_threshold": iou_threshold,
            "score_activation": False,
            "box_coding": 1,  # 1 = center format (cx, cy, w, h)
        },
    )
    graph.nodes.append(nms_node)

    # Replace graph outputs
    graph.outputs = [num_det, det_boxes, det_scores, det_classes]
    graph.cleanup().toposort()

    onnx.save(gs.export_onnx(graph), output_path)
    print(f"\nSaved NMS-augmented model to: {output_path}")
    print(f"Outputs: num_detections[1,1], boxes[1,{max_detections},4], "
          f"scores[1,{max_detections}], classes[1,{max_detections}]")


def main():
    parser = argparse.ArgumentParser(description="Add EfficientNMS_TRT to YOLO ONNX")
    parser.add_argument("--input", required=True, help="Input ONNX file")
    parser.add_argument("--output", required=True, help="Output ONNX file with NMS")
    parser.add_argument("--max_detections", type=int, default=100)
    parser.add_argument("--score_threshold", type=float, default=0.25)
    parser.add_argument("--iou_threshold", type=float, default=0.45)
    parser.add_argument("--num_classes", type=int, default=80,
                        help="Number of classes (auto-detected if standard YOLO shape)")
    args = parser.parse_args()

    add_efficient_nms(
        args.input,
        args.output,
        max_detections=args.max_detections,
        score_threshold=args.score_threshold,
        iou_threshold=args.iou_threshold,
        num_classes=args.num_classes,
    )


if __name__ == "__main__":
    main()
