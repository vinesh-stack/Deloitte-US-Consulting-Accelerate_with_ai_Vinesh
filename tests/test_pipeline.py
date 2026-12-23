import unittest
from pathlib import Path

import pandas as pd

import demo
from core.config import ensure_dirs


ROOT = Path(__file__).resolve().parent.parent
LANDING_FILES = [
    str(ROOT / "data" / "landing" / "sales_data.csv"),
    str(ROOT / "data" / "landing" / "products.csv"),
    str(ROOT / "data" / "landing" / "stores.csv"),
]


class PipelineTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ensure_dirs()

    def test_required_dependencies_and_files(self):
        for file_name in ("sales_data.csv", "products.csv", "stores.csv"):
            path = ROOT / "data" / "landing" / file_name
            self.assertTrue(path.exists(), path)
            self.assertGreater(len(pd.read_csv(path)), 0)

        import pyarrow
        import duckdb
        import plotly
        import langchain_openai

    def test_demo_executes_without_pipeline_errors(self):
        demo.run_demo()

        report = ROOT / "reports" / "report_20260813_123115.html"
        gold = ROOT / "data" / "gold_layer" / "sales_revenue_by_category_20260813_123115.parquet"

        self.assertTrue(report.exists(), report)
        self.assertTrue(gold.exists(), gold)
        self.assertGreater(report.stat().st_size, 100)

        gold_df = pd.read_parquet(gold)
        self.assertFalse(gold_df.empty)


if __name__ == "__main__":
    unittest.main()
