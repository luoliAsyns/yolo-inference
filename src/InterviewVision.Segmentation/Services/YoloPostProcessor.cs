using InterviewVision.Segmentation.Models;
using System.Buffers;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;

namespace InterviewVision.Segmentation.Services;

/// <summary>
/// Post-processing for YOLOv8-seg ONNX output:
///   1. Decode bounding boxes (already in pixel coords from ONNX)
///   2. Filter by class confidence
///   3. Per-class NMS
///   4. Decode instance masks from prototype tensor + mask coefficients
/// </summary>
public static class YoloPostProcessor
{
    private const int Nc = 80;  // COCO classes
    private const int Nm = 32;  // mask prototype channels

    public static List<Detection> Decode(float[] data, int numAnchors,
                                          float ratio, int padX, int padY,
                                          float confThr = 0.25f, float iouThr = 0.45f)
    {
        // output0 flat layout: data[channel * numAnchors + anchor] (C-order [1, 116, 8400])

        var candidates = new List<Detection>(100);
        var bestScores = new float[numAnchors];
        var bestClasses = new byte[numAnchors];

        // --- Step 1a: find best class per anchor ---
        for (int c = 0; c < Nc; c++)
        {
            int scoreOff = (4 + c) * numAnchors;
            for (int a = 0; a < numAnchors; a++)
            {
                float s = data[scoreOff + a];
                if (s > bestScores[a])
                {
                    bestScores[a] = s;
                    bestClasses[a] = (byte)c;
                }
            }
        }

        // --- Step 1b: decode boxes, filter ---
        for (int a = 0; a < numAnchors; a++)
        {
            if (bestScores[a] < confThr) continue;

            float w = data[2 * numAnchors + a];
            float h = data[3 * numAnchors + a];
            if (w <= 0 || h <= 0) continue;

            float cx = data[a];                      // ch 0
            float cy = data[1 * numAnchors + a];     // ch 1

            float x1 = (cx - w / 2 - padX) / ratio;
            float y1 = (cy - h / 2 - padY) / ratio;
            float x2 = (cx + w / 2 - padX) / ratio;
            float y2 = (cy + h / 2 - padY) / ratio;

            var maskCoeffs = new float[Nm];
            for (int m = 0; m < Nm; m++)
                maskCoeffs[m] = data[(4 + Nc + m) * numAnchors + a];

            candidates.Add(new Detection
            {
                X1 = x1, Y1 = y1, X2 = x2, Y2 = y2,
                ClassId = bestClasses[a],
                Confidence = bestScores[a],
                MaskCoeffs = maskCoeffs
            });
        }

        // --- Step 2: per-class NMS ---
        return NmsPerClass(candidates, iouThr);
    }

    // ================================================================ MASK

    /// <summary>
    /// Decode a binary mask for one detection at box resolution.
    /// proto: flattened float[32 * protoH * protoW], C-order.
    /// Coords are in original-image space; ratio/pad map back to the input (letterbox) space,
    /// then we scale to proto space (protoW/imgsz) to crop the right region.
    /// </summary>
    public static byte[] DecodeMask(Detection det, float[] proto,
                                     int protoH, int protoW,
                                     int boxW, int boxH,
                                     float ratio, int padX, int padY, int imgsz)
    {
        int np = protoH * protoW;
        var coeffs = det.MaskCoeffs;

        // --- compute proto-space box from original-image coords ---
        float pscale = (float)protoW / imgsz;  // 160 / 640 = 0.25
        float p_x1 = (det.X1 * ratio + padX) * pscale;
        float p_y1 = (det.Y1 * ratio + padY) * pscale;
        float p_x2 = (det.X2 * ratio + padX) * pscale;
        float p_y2 = (det.Y2 * ratio + padY) * pscale;

        int px1 = Math.Max(0, (int)p_x1);
        int py1 = Math.Max(0, (int)p_y1);
        int px2 = Math.Min(protoW, (int)Math.Ceiling(p_x2));
        int py2 = Math.Min(protoH, (int)Math.Ceiling(p_y2));
        int cropW = px2 - px1;
        int cropH = py2 - py1;

        if (cropW <= 0 || cropH <= 0)
        {
            var empty = ArrayPool<byte>.Shared.Rent(boxW * boxH);
            Array.Clear(empty, 0, boxW * boxH);
            return empty;
        }

        // --- compute logits for the full proto (low cost, Parallel.For) ---
        var logits = ArrayPool<float>.Shared.Rent(np);
        try
        {
            Parallel.For(0, np, p =>
            {
                var sumVec = Vector256<float>.Zero;
                int c = 0;
                for (; c <= Nm - 8; c += 8)
                {
                    var cVec = Vector256.Create(
                        coeffs[c], coeffs[c + 1], coeffs[c + 2], coeffs[c + 3],
                        coeffs[c + 4], coeffs[c + 5], coeffs[c + 6], coeffs[c + 7]);
                    var pVec = Vector256.Create(
                        proto[c * np + p], proto[(c + 1) * np + p],
                        proto[(c + 2) * np + p], proto[(c + 3) * np + p],
                        proto[(c + 4) * np + p], proto[(c + 5) * np + p],
                        proto[(c + 6) * np + p], proto[(c + 7) * np + p]);
                    sumVec = Vector256.Add(Vector256.Multiply(cVec, pVec), sumVec);
                }
                float sum = 0;
                for (int i = 0; i < Vector256<float>.Count; i++)
                    sum += sumVec.GetElement(i);
                for (; c < Nm; c++)
                    sum += coeffs[c] * proto[c * np + p];
                logits[p] = sum;
            });

            // --- crop + resize to box dimensions ---
            var mask = ArrayPool<byte>.Shared.Rent(boxW * boxH);
            float sx = (float)cropW / boxW;
            float sy = (float)cropH / boxH;
            for (int y = 0; y < boxH; y++)
            {
                int srcY = py1 + Math.Min((int)(y * sy), cropH - 1);
                int srcRow = srcY * protoW;
                int dstRow = y * boxW;
                for (int x = 0; x < boxW; x++)
                {
                    int srcX = px1 + Math.Min((int)(x * sx), cropW - 1);
                    mask[dstRow + x] = Sigmoid(logits[srcRow + srcX]) > 0.5f ? (byte)255 : (byte)0;
                }
            }
            return mask;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(logits);
        }
    }

    // ================================================================ HELPERS

    private static List<Detection> NmsPerClass(List<Detection> dets, float iouThr)
    {
        var byClass = new Dictionary<int, List<Detection>>();
        foreach (var d in dets)
        {
            if (!byClass.TryGetValue(d.ClassId, out var list))
                byClass[d.ClassId] = list = [];
            list.Add(d);
        }

        var result = new List<Detection>();
        foreach (var items in byClass.Values)
        {
            items.Sort((a, b) => b.Confidence.CompareTo(a.Confidence));
            var suppressed = new bool[items.Count];

            for (int i = 0; i < items.Count; i++)
            {
                if (suppressed[i]) continue;
                result.Add(items[i]);
                for (int j = i + 1; j < items.Count; j++)
                {
                    if (!suppressed[j] && IoU(items[i], items[j]) > iouThr)
                        suppressed[j] = true;
                }
            }
        }
        return result;
    }

    private static float IoU(Detection a, Detection b)
    {
        float xA = Math.Max(a.X1, b.X1);
        float yA = Math.Max(a.Y1, b.Y1);
        float xB = Math.Min(a.X2, b.X2);
        float yB = Math.Min(a.Y2, b.Y2);
        float interW = Math.Max(0, xB - xA);
        float interH = Math.Max(0, yB - yA);
        float inter = interW * interH;
        float areaA = (a.X2 - a.X1) * (a.Y2 - a.Y1);
        float areaB = (b.X2 - b.X1) * (b.Y2 - b.Y1);
        return inter / (areaA + areaB - inter + 1e-7f);
    }

    private static float Sigmoid(float x)
    {
        if (x >= 0) return 1f / (1f + MathF.Exp(-x));
        float exp = MathF.Exp(x);
        return exp / (1f + exp);
    }
}
