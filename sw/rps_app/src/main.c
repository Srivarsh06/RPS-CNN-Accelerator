/* RPS-CNN MicroBlaze application.
 *
 * Talks to the laptop over the USB UART (115200 8N1) and drives the CNN accelerator
 * (cnn_upload_system at 0x44A0_0000) and the HDMI game display (game GPIO).
 *
 * Commands (one command byte, then its payload). Every reply is one ASCII line.
 *   'P'                 ping                    -> "OK RPS-CNN"
 *   'I' + 1024 bytes    classify a 32x32 grayscale image (row-major, 0-255) on the
 *                       accelerator, shown on HDMI -> "R 8 pred l0 l1 l2 l3 cycles"
 *   'S' + id (0-7)      classify a stored image  -> "R id pred l0 l1 l2 l3 cycles"
 *   'B' + id (0-8)      software baseline on a stored image (8 = last upload), then the
 *                       same image on the accelerator
 *                       -> "B id sw_pred hw_pred match sw_cycles hw_cycles cnn_cycles"
 *                          sw_cycles: MicroBlaze running cnn_sw.c (timer, 100 MHz)
 *                          hw_cycles: start to DONE as software sees it (incl. AXI)
 *                          cnn_cycles: the accelerator's own cycle counter
 *   'N'                 new game: clear scores and the move history -> "OK NEW"
 *   'M' + mode byte     game mode (kept across new games, 0 after reset) -> "OK MODE m"
 *                          0 predict: the FPGA commits to its move from the player's
 *                            history BEFORE reading the image (a fair game)
 *                          1 read hand: the FPGA classifies the hand first and plays the
 *                            move that beats it; the reply comes at the same time as in
 *                            mode 0, so the player can't tell the difference
 *   'G' + 1024 bytes    play a round, then classify the player's hand
 *   'Q' + 128 bytes     the same round with a black/white image packed 8 pixels per byte
 *                       (row-major, first pixel in bit 7; 1 = 255, 0 = 0): the skin-mask
 *                       input in 1/8 of the UART time (11 ms instead of 89 ms). Same reply.
 *                       -> "G player fpga outcome player_score fpga_score predicted"
 *                          outcome: 0 no hand, 1 player wins, 2 FPGA wins, 3 tie
 *                          predicted: the move the FPGA countered (in mode 1, the hand
 *                          it read)
 *   'X'                 leave game mode          -> "OK EXIT"
 * Errors reply "E <reason>".
 */
#include <stdint.h>
#include "xil_io.h"
#include "xil_printf.h"
#include "xuartlite_l.h"
#include "xtmrctr_l.h"
#include "cnn_sw.h"

/* Address map (scripts/mb_block.tcl) */
#define GPIO_BASE   0x40000000u
#define UART_BASE   0x40600000u
#define TIMER_BASE  0x41C00000u
#define CNN_BASE    0x44A00000u

/* CNN registers (rtl/inference_axi_lite.sv) */
#define CNN_CONTROL     0x000u   /* write 1: start */
#define CNN_STATUS      0x004u   /* [0] busy [1] done [2] error; write 2: clear done */
#define CNN_IMAGE_ID    0x008u   /* 0-7 stored, 8 uploaded */
#define CNN_PREDICTION  0x00Cu
#define CNN_LOGIT0      0x010u
#define CNN_CYCLES      0x020u
#define CNN_INT8_WIN    0x400u   /* uploaded INT8 image, read by the CNN */
#define CNN_GRAY_WIN    0x800u   /* uploaded grayscale image, shown on HDMI */

#define UPLOAD_ID 8

static uint8_t gray_buf[1024];
static int8_t  int8_buf[1024];
static int     have_upload = 0;

/* ---------------- timer: free-running 32-bit counter at 100 MHz ---------------- */
static void timer_init(void)
{
    XTmrCtr_SetControlStatusReg(TIMER_BASE, 0, 0);
    XTmrCtr_SetLoadReg(TIMER_BASE, 0, 0);
    XTmrCtr_LoadTimerCounterReg(TIMER_BASE, 0);
    XTmrCtr_SetControlStatusReg(TIMER_BASE, 0, XTC_CSR_ENABLE_TMR_MASK | XTC_CSR_AUTO_RELOAD_MASK);
}

static inline uint32_t timer_now(void)
{
    return XTmrCtr_GetTimerCounterReg(TIMER_BASE, 0);
}

/* ---------------- UART ---------------- */
static uint8_t uart_get(void)
{
    return XUartLite_RecvByte(UART_BASE);
}

static void uart_get_image(void)
{
    for (int i = 0; i < 1024; i++) gray_buf[i] = uart_get();
}

/* 128 bytes, 8 black/white pixels each, first pixel in bit 7 (numpy.packbits) */
static void uart_get_packed_image(void)
{
    for (int i = 0; i < 128; i++) {
        uint8_t b = uart_get();
        for (int k = 0; k < 8; k++) gray_buf[8 * i + k] = (b & (0x80u >> k)) ? 255u : 0u;
    }
}

/* ---------------- accelerator ---------------- */
typedef struct {
    int      prediction;
    int32_t  logits[4];
    uint32_t cnn_cycles;    /* accelerator's own count */
    uint32_t total_cycles;  /* start to DONE as seen by software */
    int      error;
} hw_result_t;

/* Grayscale -> INT8 exactly as python/int8_reference.quantize_pixels (input peak 255) */
static void quantize_upload(void)
{
    for (int i = 0; i < 1024; i++) {
        uint32_t q = (2u * gray_buf[i] * 127u + 255u) / 510u;
        int8_buf[i] = (int8_t)(q > 127u ? 127u : q);
    }
}

static void write_upload(void)
{
    for (int w = 0; w < 256; w++) {
        const uint8_t *g = gray_buf + 4 * w;
        const uint8_t *q = (const uint8_t *)int8_buf + 4 * w;
        Xil_Out32(CNN_BASE + CNN_INT8_WIN + 4 * w, q[0] | q[1] << 8 | q[2] << 16 | (uint32_t)q[3] << 24);
        Xil_Out32(CNN_BASE + CNN_GRAY_WIN + 4 * w, g[0] | g[1] << 8 | g[2] << 16 | (uint32_t)g[3] << 24);
    }
    have_upload = 1;
}

static void hw_run(int id, hw_result_t *r)
{
    Xil_Out32(CNN_BASE + CNN_STATUS, 2);        /* clear an old DONE */
    Xil_Out32(CNN_BASE + CNN_IMAGE_ID, id);
    uint32_t t0 = timer_now();
    Xil_Out32(CNN_BASE + CNN_CONTROL, 1);
    uint32_t status;
    do status = Xil_In32(CNN_BASE + CNN_STATUS); while ((status & 0x6) == 0);
    r->total_cycles = timer_now() - t0;
    r->error = (status >> 2) & 1;
    r->prediction = Xil_In32(CNN_BASE + CNN_PREDICTION) & 3;
    for (int c = 0; c < 4; c++) r->logits[c] = (int32_t)Xil_In32(CNN_BASE + CNN_LOGIT0 + 4 * c);
    r->cnn_cycles = Xil_In32(CNN_BASE + CNN_CYCLES);
    Xil_Out32(CNN_BASE + CNN_STATUS, 2);
}

static void print_result(int id, const hw_result_t *r)
{
    xil_printf("R %d %d %d %d %d %d %d\r\n", id, r->prediction,
               r->logits[0], r->logits[1], r->logits[2], r->logits[3], r->cnn_cycles);
}

/* ---------------- game ---------------- */
/* Moves: 0 rock, 1 paper, 2 scissors (3 = no hand). beats(m) wins against m. */
#define BEATS(m) (((m) + 1) % 3)

static uint8_t  history[2];           /* player's last two moves */
static int      rounds = 0;           /* valid rounds played */
static uint8_t  count1[3][3];         /* count1[prev][next] */
static uint8_t  count2[3][3][3];      /* count2[prev2][prev][next] */
static uint8_t  count0[3];
static int      player_score = 0, fpga_score = 0;
static uint32_t lfsr = 0xACE1u;
static uint32_t game_word = 0;
static int      read_hand = 0;        /* 'M' mode: 0 predict, 1 read the hand first */

static int rand3(void)
{
    lfsr ^= timer_now();
    lfsr ^= lfsr << 13; lfsr ^= lfsr >> 17; lfsr ^= lfsr << 5;
    return (int)(lfsr % 3u);
}

/* Most frequent next move in counts[3], or -1 if no data / no unique leader */
static int argmax3(const uint8_t *c)
{
    int best = 0;
    for (int m = 1; m < 3; m++) if (c[m] > c[best]) best = m;
    int ties = 0;
    for (int m = 0; m < 3; m++) if (c[m] == c[best]) ties++;
    return (c[best] == 0 || ties > 1) ? -1 : best;
}

/* Predict the player's next move: second-order Markov model, falling back to first
 * order, then overall frequency, then random. Counts are halved when one reaches 16 so
 * the model follows a player who changes strategy. */
static int predict_player(void)
{
    int p = -1;
    if (rounds >= 2) p = argmax3(count2[history[0]][history[1]]);
    if (p < 0 && rounds >= 1) p = argmax3(count1[history[1]]);
    if (p < 0) p = argmax3(count0);
    if (p < 0) p = rand3();
    return p;
}

static void decay(uint8_t *c, int n)
{
    for (int i = 0; i < n; i++) c[i] >>= 1;
}

static void learn(int move)
{
    if (rounds >= 2) {
        uint8_t *c = count2[history[0]][history[1]];
        if (++c[move] >= 16) decay(c, 3);
    }
    if (rounds >= 1) {
        uint8_t *c = count1[history[1]];
        if (++c[move] >= 16) decay(c, 3);
    }
    if (++count0[move] >= 16) decay(count0, 3);
    history[0] = history[1];
    history[1] = (uint8_t)move;
    rounds++;
}

static uint32_t bcd(int n)
{
    if (n > 99) n = 99;
    return (uint32_t)((n / 10) << 4 | (n % 10));
}

static void show_game(int mode, int player, int fpga, int outcome)
{
    game_word = mode ? ((bcd(fpga_score) << 16) | (bcd(player_score) << 8) | 0x80u |
                        ((uint32_t)outcome << 4) | ((uint32_t)player << 2) | (uint32_t)fpga) : 0;
    Xil_Out32(GPIO_BASE, game_word);
}

static void new_game(void)
{
    for (int a = 0; a < 3; a++) {
        count0[a] = 0;
        for (int b = 0; b < 3; b++) {
            count1[a][b] = 0;
            for (int c = 0; c < 3; c++) count2[a][b][c] = 0;
        }
    }
    rounds = 0;
    history[0] = history[1] = 0;
    player_score = fpga_score = 0;
    show_game(0, 0, 0, 0);
}

static void play_round(int packed)
{
    /* Commit to a move before the image arrives (mode 1 replaces it after the CNN) */
    int predicted = predict_player();
    int fpga = BEATS(predicted);

    if (packed) uart_get_packed_image(); else uart_get_image();
    quantize_upload();
    write_upload();
    hw_result_t r;
    hw_run(UPLOAD_ID, &r);

    int player = r.prediction, outcome;
    if (read_hand && player != 3) {   /* no hand: keep the predicted move */
        predicted = player;
        fpga = BEATS(player);
    }
    if (player == 3)                outcome = 0;
    else if (player == fpga)        outcome = 3;
    else if (fpga == BEATS(player)) { outcome = 2; fpga_score++; }
    else                            { outcome = 1; player_score++; }
    if (player != 3) learn(player);
    show_game(1, player, fpga, outcome);
    xil_printf("G %d %d %d %d %d %d\r\n", player, fpga, outcome, player_score, fpga_score, predicted);
}

/* ---------------- software baseline ---------------- */
static void baseline(int id)
{
    const int8_t *img;
    if (id == UPLOAD_ID) {
        if (!have_upload) { xil_printf("E no upload\r\n"); return; }
        img = int8_buf;
    } else {
        img = cnn_sw_stored_image(id);
    }

    int32_t sw_logits[4];
    uint32_t t0 = timer_now();
    int sw_pred = cnn_sw_infer(img, sw_logits);
    uint32_t sw_cycles = timer_now() - t0;

    hw_result_t r;
    hw_run(id, &r);
    int match = !r.error && sw_pred == r.prediction;
    for (int c = 0; c < 4; c++) match &= sw_logits[c] == r.logits[c];
    if (id != UPLOAD_ID) {
        const int32_t *golden = cnn_sw_expected_logits(id);
        for (int c = 0; c < 4; c++) match &= sw_logits[c] == golden[c];
    }
    xil_printf("B %d %d %d %d %d %d %d\r\n", id, sw_pred, r.prediction, match,
               sw_cycles, r.total_cycles, r.cnn_cycles);
}

int main(void)
{
    timer_init();
    new_game();
    xil_printf("OK RPS-CNN\r\n");

    for (;;) {
        uint8_t cmd = uart_get();
        hw_result_t r;
        int id;
        switch (cmd) {
        case 'P':
            xil_printf("OK RPS-CNN\r\n");
            break;
        case 'I':
            uart_get_image();
            quantize_upload();
            write_upload();
            hw_run(UPLOAD_ID, &r);
            print_result(UPLOAD_ID, &r);
            break;
        case 'S':
            id = uart_get();
            if (id > 7) { xil_printf("E bad id\r\n"); break; }
            hw_run(id, &r);
            print_result(id, &r);
            break;
        case 'B':
            id = uart_get();
            if (id > 8) { xil_printf("E bad id\r\n"); break; }
            baseline(id);
            break;
        case 'N':
            new_game();
            xil_printf("OK NEW\r\n");
            break;
        case 'G':
            play_round(0);
            break;
        case 'Q':
            play_round(1);
            break;
        case 'M':
            id = uart_get();
            if (id > 1) { xil_printf("E bad mode\r\n"); break; }
            read_hand = id;
            xil_printf("OK MODE %d\r\n", read_hand);
            break;
        case 'X':
            show_game(0, 0, 0, 0);
            xil_printf("OK EXIT\r\n");
            break;
        case '\r': case '\n': case ' ':
            break;
        default:
            xil_printf("E unknown command\r\n");
            break;
        }
    }
    return 0;
}
