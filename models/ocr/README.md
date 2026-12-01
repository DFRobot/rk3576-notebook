# OCR models (RK3576)

- `ppocrv4_det.rknn` — DB detector, uint8 BGR, ImageNet mean/std baked in convert.
- `ppocrv4_rec.rknn` — CTC recognizer, float `/255` BGR NHWC.

Rec convert note (toolkit2 2.5 / RK3576): plain FP16 build overflows → board NaN.
Rebuild with `op_target={'Add': 'cpu'}` (and mean/std `0`/`1`). Zoo per-tensor
`p2o.Add.235_shape4` names are often invalid after IR fuse on 2.5.
