"""Tests for rps_game.py, the Python port of the FPGA's strategy in sw/rps_app/src/main.c.

    python -m unittest test_rps_game -v
"""

import random
import unittest

import numpy as np

from rps_game import OfflineOpponent, Strategy, argmax3, beats, pack_mask, unpack_mask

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

    def test_read_hand_beats_every_move(self):
        """main.c 'M' 1: the CNN's reading decides the FPGA's move, whatever it predicted."""
        for hand in (ROCK, PAPER, SCISSORS):
            logits = [0, 0, 0, 0]
            logits[hand] = 5
            o = OfflineOpponent(lambda gray: logits, RigidRandom(hand))  # predicts the hand too
            o.set_mode(True)
            for predicted in (ROCK, PAPER, SCISSORS):
                o.strategy.rng = RigidRandom(predicted)
                o.begin_round()
                r = o.finish_round(None)
                self.assertEqual((r["fpga"], r["outcome"], r["predicted"]), (beats(hand), 2, hand))
            self.assertEqual((r["player_score"], r["fpga_score"]), (0, 3))

    def test_read_hand_no_hand_keeps_the_prediction(self):
        o = OfflineOpponent(lambda gray: [0, 0, 0, 5], RigidRandom(PAPER))
        o.set_mode(True)
        o.begin_round()
        r = o.finish_round(None)
        self.assertEqual((r["player"], r["fpga"], r["outcome"], r["predicted"]), (NONE, SCISSORS, 0, PAPER))
        self.assertEqual(o.strategy.rounds, 0)

    def test_read_hand_still_learns_and_mode_switches_back(self):
        o = OfflineOpponent(lambda gray: [5, 0, 0, 0], RigidRandom(SCISSORS))
        o.set_mode(True)
        for _ in range(3):
            o.begin_round()
            o.finish_round(None)
        self.assertEqual(o.strategy.count0, [3, 0, 0])   # the Markov model kept learning
        o.set_mode(False)
        o.begin_round()
        r = o.finish_round(None)
        self.assertEqual((r["predicted"], r["fpga"]), (ROCK, PAPER))   # prediction from history



class PackedRoundTest(unittest.TestCase):
    """main.c 'Q': the skin mask as 128 bytes, 8 pixels per byte, first pixel in bit 7."""

    def test_bit_order(self):
        gray = np.zeros((32, 32), np.uint8)
        gray[0, 0] = gray[0, 9] = gray[31, 31] = 255
        data = pack_mask(gray)
        self.assertEqual(len(data), 128)
        self.assertEqual((data[0], data[1], data[127]), (0x80, 0x40, 0x01))

    def test_round_trip(self):
        gray = np.random.default_rng(0).choice(np.array([0, 255], np.uint8), (32, 32))
        np.testing.assert_array_equal(unpack_mask(pack_mask(gray)), gray)

    def test_rejects_gray_images(self):
        gray = np.full((32, 32), 255, np.uint8)
        gray[3, 3] = 128
        with self.assertRaises(ValueError):
            pack_mask(gray)

    def test_offline_packed_round_sees_the_same_image(self):
        gray = np.random.default_rng(1).choice(np.array([0, 255], np.uint8), (32, 32))
        seen = []
        o = OfflineOpponent(lambda g: seen.append(g.copy()) or [0, 5, 0, 0], RigidRandom(ROCK))
        o.begin_round(packed=True)
        self.assertEqual(o.finish_round(gray)["player"], PAPER)
        np.testing.assert_array_equal(seen[0], gray)


class RoundLogTest(unittest.TestCase):
    """webcam_game.RoundLog: frames saved under the CNN's label, moved on correction."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        from webcam_game import RoundLog
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.log = RoundLog(root=self.root)
        self.gray = np.full((32, 32), 120, np.uint8)
        self.crop = np.full((64, 64, 3), 120, np.uint8)

    def tearDown(self):
        self.tmp.cleanup()

    def play(self, cnn, game=1):
        return self.log.add(game, self.gray, self.crop, {"player": cnn, "fpga": 0, "outcome": 0})

    def files(self):
        return sorted(str(p.relative_to(self.log.dir)).replace("\\", "/") for p in self.log.dir.rglob("*.*"))

    def test_outline_round_saves_background_and_moves_it(self):
        self.log.add(1, np.zeros((32, 32), np.uint8), self.crop, {"player": 3, "fpga": 0, "outcome": 0},
                     bg_crop=self.crop)
        self.assertEqual(self.files(), ["none/001.png", "none/001_bg.jpg", "none/001_crop.jpg"])
        self.log.correct(0)
        self.assertEqual(self.files(), ["rock/001.png", "rock/001_bg.jpg", "rock/001_crop.jpg"])

    def test_saved_under_cnn_label_then_moved(self):
        self.play(1)
        self.assertEqual(self.files(), ["paper/001.png", "paper/001_crop.jpg"])
        self.log.correct(2)
        self.assertEqual(self.files(), ["scissors/001.png", "scissors/001_crop.jpg"])
        self.log.correct(0)            # a second correction moves it again
        self.assertEqual(self.files(), ["rock/001.png", "rock/001_crop.jpg"])

    def test_confirming_keeps_files_and_is_not_a_misread(self):
        self.play(0)
        self.log.correct(0)
        self.assertEqual(self.files(), ["rock/001.png", "rock/001_crop.jpg"])
        self.assertTrue(self.log.summary()[0].startswith("CNN misread 0 of 1 rounds"))

    def test_summary_counts_misreads_and_writes_log(self):
        self.play(2); self.log.correct(1)          # paper read as scissors
        self.play(0)                               # uncorrected: counts as correct
        self.play(2, game=2); self.log.correct(1)  # paper read as scissors again
        lines = self.log.summary()
        self.assertTrue(lines[0].startswith("CNN misread 2 of 3 rounds"))
        self.assertIn("  paper read as scissors: 2", lines)
        rows = (self.log.dir / "log.csv").read_text().splitlines()
        self.assertEqual(rows[1], "1,1,scissors,paper,1,rock,no hand,1")
        self.assertEqual(len(rows), 4)
        # the dataset builder reads the session like a recorded one
        from prep_webcam import load_session
        images, labels = load_session(self.log.dir)
        self.assertEqual(sorted(labels), [0, 1, 1])

    def test_blank_frames_and_no_save(self):
        # an all-black outline (empty box) is still saved; a black camera frame is not
        self.log.add(1, np.zeros((32, 32), np.uint8), np.zeros_like(self.crop), {"player": 3, "fpga": 0, "outcome": 3})
        self.assertIsNone(self.log.dir)
        self.log.correct(1)                        # nothing on disk to move
        from webcam_game import RoundLog
        off = RoundLog(root=self.root, save=False)
        off.add(1, self.gray, self.crop, {"player": 0, "fpga": 0, "outcome": 0})
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
