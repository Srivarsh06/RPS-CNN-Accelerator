#ifndef CNN_SW_H
#define CNN_SW_H
#include <stdint.h>

/* Run the INT8 CNN in software; returns the predicted class and fills logits[4]. */
int cnn_sw_infer(const int8_t image[1024], int32_t logits[4]);

/* The eight exported images and their golden logits (from model_data.h) */
const int8_t *cnn_sw_stored_image(int id);
const int32_t *cnn_sw_expected_logits(int id);

#endif
