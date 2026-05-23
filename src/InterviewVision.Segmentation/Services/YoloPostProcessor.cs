using InterviewVision.Segmentation.Models;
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
    /// </summary>
    public static byte[] DecodeMask(Detection det, float[] proto,
                                     int protoH, int protoW, int boxW, int boxH)
    {
        int np = protoH * protoW;
        var coeffs = det.MaskCoeffs;

        var logits = new float[np];
        Parallel.For(0, np, p =>
        {
            float sum = 0;
            for (int c = 0; c < Nm; c++)
                sum += coeffs[c] * proto[c * np + p];
            logits[p] = sum;
        });

        var mask = new byte[boxW * boxH];
        float sx = (float)protoW / boxW;
        float sy = (float)protoH / boxH;
        for (int y = 0; y < boxH; y++)
        {
            int py = Math.Min((int)(y * sy), protoH - 1);
            int srcRow = py * protoW;
            int dstRow = y * boxW;
            for (int x = 0; x < boxW; x++)
            {
                int px = Math.Min((int)(x * sx), protoW - 1);
                mask[dstRow + x] = Sigmoid(logits[srcRow + px]) > 0.5f ? (byte)255 : (byte)0;
            }
        }
        return mask;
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
