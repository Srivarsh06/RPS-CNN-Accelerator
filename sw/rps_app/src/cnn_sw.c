/* Software baseline: the same INT8 CNN as the accelerator, bit-exact, in plain C.
 * conv1 3x3 (1->CONV1_CH) + requant + ReLU + 2x2 pool, conv2 3x3 (CONV1_CH->CONV2_CH)
 * + requant + ReLU + pool, fc (CONV2_CH*36)->4, argmax (lowest index wins ties). Arithmetic follows python/int8_reference.py. */
#include "cnn_sw.h"
#include "model_data.h"

/* Signed division by 2^shift, rounding to nearest with ties away from zero, then
 * saturation to [0, 127] (requantize to [-127, 127] followed by ReLU). */
static int8_t requant_relu(int32_t acc, int32_t mult, int shift)
{
    int64_t prod = (int64_t)acc * mult;
    int64_t half = (int64_t)1 << (shift - 1);
    int64_t r = prod < 0 ? -((-prod + half) >> shift) : (prod + half) >> shift;
    if (r < 0) return 0;
    if (r > 127) return 127;
    return (int8_t)r;
}

/* Valid 3x3 convolution of cin x h x w, then requant + ReLU + 2x2 max pool. */
static void conv_pool(const int8_t *in, int cin, int h, int w,
                      const int8_t *weights, const int32_t *bias, int cout,
                      int32_t mult, int shift, int8_t *out)
{
    const int oh = h - 2, ow = w - 2, ph = oh / 2, pw = ow / 2;
    for (int o = 0; o < cout; o++) {
        for (int py = 0; py < ph; py++) {
            for (int px = 0; px < pw; px++) {
                int8_t best = 0;   /* ReLU output is >= 0 */
                for (int dy = 0; dy < 2; dy++) {
                    for (int dx = 0; dx < 2; dx++) {
                        const int y = 2 * py + dy, x = 2 * px + dx;
                        int32_t acc = bias[o];
                        for (int c = 0; c < cin; c++) {
                            const int8_t *src = in + (c * h + y) * w + x;
                            const int8_t *k = weights + (o * cin + c) * 9;
                            acc += src[0] * k[0] + src[1] * k[1] + src[2] * k[2]
                                 + src[w] * k[3] + src[w + 1] * k[4] + src[w + 2] * k[5]
                                 + src[2 * w] * k[6] + src[2 * w + 1] * k[7] + src[2 * w + 2] * k[8];
                        }
                        int8_t v = requant_relu(acc, mult, shift);
                        if (v > best) best = v;
                    }
                }
                out[(o * ph + py) * pw + px] = best;
            }
        }
    }
}

int cnn_sw_infer(const int8_t image[1024], int32_t logits[4])
{
    enum { FC_IN = CONV2_CH * 6 * 6 };
    static int8_t pool1[CONV1_CH * 15 * 15];
    static int8_t pool2[FC_IN];

    conv_pool(image, 1, 32, 32, CONV1_W, CONV1_B, CONV1_CH, CONV1_MULT, CONV1_SHIFT, pool1);
    conv_pool(pool1, CONV1_CH, 15, 15, CONV2_W, CONV2_B, CONV2_CH, CONV2_MULT, CONV2_SHIFT, pool2);

    int best = 0;
    for (int o = 0; o < 4; o++) {
        int32_t acc = FC_B[o];
        for (int i = 0; i < FC_IN; i++) acc += pool2[i] * FC_W[o * FC_IN + i];
        logits[o] = acc;
        if (acc > logits[best]) best = o;
    }
    return best;
}

const int8_t *cnn_sw_stored_image(int id)
{
    return IMAGES_INT8 + 1024 * id;
}

const int32_t *cnn_sw_expected_logits(int id)
{
    return EXPECTED_LOGITS + 4 * id;
}
