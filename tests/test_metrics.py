import unittest, sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from run import metrics,generate,SPECS
class TestBenchmark(unittest.TestCase):
 def test_confusion(self):
  r=metrics(np.array([0,0,1,1]),np.array([.1,.9,.8,.2]),.5)
  self.assertEqual((r['tp'],r['fp'],r['tn'],r['fn']),(1,1,1,1));self.assertEqual(r['recall'],.5)
 def test_reproducibility(self):
  pd.testing.assert_frame_equal(generate('fraud',100,42),generate('fraud',100,42))
 def test_splits(self):
  for k,(n,s,cols,*_) in SPECS.items():
   d=pd.read_csv(ROOT/'data'/f'{k}.csv');self.assertEqual(len(d),n+s);self.assertTrue(d.case_id.is_unique);self.assertNotIn('label',cols);self.assertEqual((d.split=='holdout').sum(),n//5)
 def test_counts(self):
  d=pd.read_csv(ROOT/'reports/metrics.csv');self.assertTrue(((d.tp+d.fp+d.tn+d.fn)==d.n).all());self.assertEqual(len(pd.read_csv(ROOT/'reports/threshold_grid.csv')),480)
 def test_gate(self):
  d=pd.read_csv(ROOT/'reports/drift.csv');self.assertFalse(bool(d.loc[d.use_case=='dlp','validation_constraints_met'].iloc[0]))
if __name__=='__main__': unittest.main()
