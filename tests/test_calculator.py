import unittest

from ai_agent.calculator import evaluate


class CalculatorTest(unittest.TestCase):
    def test_symbols(self):
        self.assertEqual(evaluate("2+2"), [("2+2", "4")])
        self.assertEqual(evaluate("90x90"), [("90x90", "8100")])
        self.assertEqual(evaluate("10 - 3"), [("10 - 3", "7")])

    def test_words(self):
        self.assertEqual(evaluate("12 times 12"), [("12 * 12", "144")])
        self.assertEqual(evaluate("8 plus 5"), [("8 + 5", "13")])
        self.assertEqual(evaluate("9 divided by 3"), [("9 / 3", "3")])

    def test_chained(self):
        self.assertEqual(evaluate("2+3*4"), [("2+3*4", "14")])

    def test_decimals(self):
        self.assertEqual(evaluate("15 / 4"), [("15 / 4", "3.75")])

    def test_division_by_zero_skipped(self):
        self.assertEqual(evaluate("5 / 0"), [])

    def test_no_arithmetic(self):
        self.assertEqual(evaluate("what is the capital of France?"), [])

    def test_multiply_symbol(self):
        self.assertEqual(evaluate("6 × 7"), [("6 * 7", "42")])


if __name__ == "__main__":
    unittest.main()
