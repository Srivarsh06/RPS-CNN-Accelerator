"""Tests for rps_game.py, the Python port of the FPGA's strategy in sw/rps_app/src/main.c.

    python -m unittest test_rps_game -v
"""

import random
import unittest

import numpy as np

from rps_game import OfflineOpponent, Strategy, argmax3, beats

ROCK, PAPER, SCISSORS, NONE = range(4)


class RigidRandom(random.Random):
    """randrange always returns a fixed move, so the random fallback is visible."""

    def __init__(self, move):
        super().__init__(0)
        self.move = move

    def randrange(self, n):
        return self.move


class StrategyTest(unittest.TestCase):
    def test_beats(self):
        self.assertEqual([beats(m) for m in (ROCK, PAPER, SCISSORS)], [PAPER, SCISSORS, ROCK])

    def test_argmax3(self):
        self.assertEqual(argmax3([0, 0, 0]), -1)       # no data
        self.assertEqual(argmax3([2, 2, 1]), -1)       # tie for the lead
        self.assertEqual(argmax3([1, 3, 2]), PAPER)
        self.assertEqual(argmax3([0, 0, 1]), SCISSORS)

    def test_scoring_table(self):
        names = {0: "no hand", 1: "player", 2: "fpga", 3: "tie"}
        expected = {(ROCK, ROCK): 3, (ROCK, PAPER): 2, (ROCK, SCISSORS): 1,
                    (PAPER, ROCK): 1, (PAPER, PAPER): 3, (PAPER, SCISSORS): 2,
                    (SCISSORS, ROCK): 2, (SCISSORS, PAPER): 1, (SCISSORS, SCISSORS): 3}
        for (player, fpga), outcome in expected.items():
            s = Strategy()
            self.assertEqual(s.score(player, fpga), outcome, (player, fpga))
            self.assertEqual((s.player_score, s.fpga_score), (int(outcome == 1), int(outcome == 2)),
                             names[outcome])
        for fpga in (ROCK, PAPER, SCISSORS):
            s = Strategy()
            self.assertEqual(s.score(NONE, fpga), 0)
            self.assertEqual((s.rounds, s.count0), (0, [0, 0, 0]))   # no hand: nothing learned

    def test_first_round_is_random(self):
        for move in range(3):
            self.assertEqual(Strategy(RigidRandom(move)).predict_player(), move)

    def test_counters_a_repeated_move(self):
        """docs/microblaze.md: the FPGA switched to the counter-move after two repeats."""
        s = Strategy(RigidRandom(SCISSORS))
        s.score(ROCK, s.predict_player())
        self.assertEqual(s.predict_player(), ROCK)     # overall frequency: rock
        s.score(ROCK, beats(s.predict_player()))
        self.assertEqual(beats(s.predict_player()), PAPER)

    def test_first_and_second_order(self):
        s = Strategy(RigidRandom(ROCK))
        for move in (ROCK, PAPER, ROCK, PAPER, ROCK):
            s.score(move, ROCK)
        # after (paper, rock) the player once played paper, so second order predicts paper
        self.assertEqual(s.history, [PAPER, ROCK])
        self.assertEqual(s.count2[PAPER][ROCK], [0, 1, 0])   # (paper, rock) -> paper once
        self.assertEqual(s.predict_player(), PAPER)
        # an unseen second-order context falls back to first order
        s = Strategy(RigidRandom(ROCK))
        for move in (SCISSORS, PAPER, SCISSORS, SCISSORS):
            s.score(move, ROCK)
        self.assertEqual(s.count2[SCISSORS][SCISSORS], [0, 0, 0])
        self.assertEqual(s.count1[SCISSORS], [0, 1, 1])      # tie -> overall frequency
        self.assertEqual(s.predict_player(), SCISSORS)

    def test_decay_at_16(self):
        s = Strategy()
        for _ in range(15):
            s.score(ROCK, ROCK)
        self.assertEqual(s.count0, [15, 0, 0])
        s.score(ROCK, ROCK)
        self.assertEqual(s.count0, [8, 0, 0])               # reached 16: halved
        s.score(PAPER, ROCK)
        self.assertEqual(s.count0, [8, 1, 0])

    def test_new_game_clears_everything(self):
        s = Strategy()
        for move in (ROCK, PAPER, SCISSORS):
            s.score(move, ROCK)
        s.new_game()
        self.assertEqual((s.rounds, s.player_score, s.fpga_score, s.count0), (0, 0, 0, [0, 0, 0]))


class OfflineOpponentTest(unittest.TestCase):
    def test_commits_before_seeing_the_image(self):
        seen = []

        def classify(gray):
            seen.append(gray)
            return [0, 0, 5, 0]          # scissors

        o = OfflineOpponent(classify, RigidRandom(SCISSORS))
        o.begin_round()
        self.assertEqual(seen, [])       # the move is fixed before any image arrives
        r = o.finish_round(np.zeros((32, 32), np.uint8))
        self.assertEqual(r, {"player": SCISSORS, "fpga": ROCK, "outcome": 2, "player_score": 0,
                             "fpga_score": 1, "predicted": SCISSORS})

    def test_argmax_tie_takes_the_lowest_class(self):
        o = OfflineOpponent(lambda gray: [3, 3, 1, 3], RigidRandom(ROCK))
        o.begin_round()
        self.assertEqual(o.finish_round(None)["player"], ROCK)


if __name__ == "__main__":
    unittest.main()
