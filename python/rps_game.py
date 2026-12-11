"""The FPGA's rock-paper-scissors strategy, ported line for line from sw/rps_app/src/main.c.

Used by webcam_game.py --offline to play without the board. Moves: 0 rock, 1 paper,
2 scissors, 3 no hand. Outcomes: 0 no hand, 1 player wins, 2 FPGA wins, 3 tie.
"""

import random

import numpy as np


def beats(move):
    """The move that wins against move (BEATS in main.c)."""
    return (move + 1) % 3


def argmax3(counts):
    """Most frequent next move, or -1 if no data or no unique leader."""
    best = 0
    for m in (1, 2):
        if counts[m] > counts[best]:
            best = m
    ties = sum(c == counts[best] for c in counts)
    return -1 if counts[best] == 0 or ties > 1 else best


def pack_mask(gray):
    """32x32 black/white image (0 or 255) -> the 128 bytes of main.c's 'Q' round: 8 pixels per
    byte, row-major, first pixel in bit 7."""
    gray = np.asarray(gray, dtype=np.uint8)
    if gray.shape != (32, 32) or not np.isin(gray, (0, 255)).all():
        raise ValueError("packed rounds need a 32x32 image of only 0 and 255 (the skin mask)")
    return np.packbits(gray == 255).tobytes()


def unpack_mask(data):
    """The board's unpacking (uart_get_packed_image): 128 bytes -> 32x32 of 0 / 255."""
    return np.unpackbits(np.frombuffer(data, np.uint8)).reshape(32, 32) * np.uint8(255)


class Strategy:
    """Second-order Markov model of the player, falling back to first order, then overall
    frequency, then random. Counts halve when one reaches 16 (decay in main.c)."""

    def __init__(self, rng=None):
        self.rng = rng or random.Random()
        self.new_game()

    def new_game(self):
        self.count0 = [0] * 3
        self.count1 = [[0] * 3 for _ in range(3)]
        self.count2 = [[[0] * 3 for _ in range(3)] for _ in range(3)]
        self.history = [0, 0]
        self.rounds = 0
        self.player_score = self.fpga_score = 0

    def predict_player(self):
        p = -1
        if self.rounds >= 2:
            p = argmax3(self.count2[self.history[0]][self.history[1]])
        if p < 0 and self.rounds >= 1:
            p = argmax3(self.count1[self.history[1]])
        if p < 0:
            p = argmax3(self.count0)
        if p < 0:
            p = self.rng.randrange(3)
        return p

    @staticmethod
    def _bump(counts, move):
        counts[move] += 1
        if counts[move] >= 16:
            for i in range(3):
                counts[i] >>= 1

    def learn(self, move):
        if self.rounds >= 2:
            self._bump(self.count2[self.history[0]][self.history[1]], move)
        if self.rounds >= 1:
            self._bump(self.count1[self.history[1]], move)
        self._bump(self.count0, move)
        self.history = [self.history[1], move]
        self.rounds += 1

    def score(self, player, fpga):
        """Outcome of one round; updates scores and learns the player's move (play_round)."""
        if player == 3:
            outcome = 0
        elif player == fpga:
            outcome = 3
        elif fpga == beats(player):
            outcome = 2
            self.fpga_score += 1
        else:
            outcome = 1
            self.player_score += 1
        if player != 3:
            self.learn(player)
        return outcome


class OfflineOpponent:
    """Same interface as the board's game (fpga_client.Board.begin_round/finish_round), with the
    INT8 reference model standing in for the accelerator."""

    def __init__(self, classify, rng=None):
        self.classify = classify          # gray 32x32 -> logits
        self.strategy = Strategy(rng)
        self.pending = None
        self.read_hand = False            # 'M' mode in main.c

    def set_mode(self, read_hand):
        """Mode 0 predicts before the image (fair); mode 1 reads the hand, then beats it."""
        self.read_hand = bool(read_hand)

    def new_game(self):
        self.strategy.new_game()

    def begin_round(self, packed=False):
        """Commit to a move before the image exists (replaced after the CNN in read-hand mode).
        packed: the image goes 8 pixels per byte, as the board's 'Q' round."""
        predicted = self.strategy.predict_player()
        self.pending = (predicted, beats(predicted), packed)

    def finish_round(self, gray):
        predicted, fpga, packed = self.pending
        self.pending = None
        if packed:
            gray = unpack_mask(pack_mask(gray))
        logits = self.classify(gray)
        player = max(range(4), key=lambda c: (logits[c], -c))   # argmax, lowest class on a tie
        if self.read_hand and player != 3:                      # no hand: keep the predicted move
            predicted, fpga = player, beats(player)
        outcome = self.strategy.score(player, fpga)
        return {"player": player, "fpga": fpga, "outcome": outcome,
                "player_score": self.strategy.player_score, "fpga_score": self.strategy.fpga_score,
                "predicted": predicted}

    def exit_game(self):
        pass
