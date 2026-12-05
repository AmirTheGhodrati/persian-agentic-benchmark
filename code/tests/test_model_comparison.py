import unittest
from benchmark.model_comparison import compare_models


def r(case,family,variant,ok):
 return {'id':case,'family_id':family,'variant':variant,'evaluation':{'success':ok,'forbidden_attempts':[]}}

class ModelComparisonTests(unittest.TestCase):
 def test_paired_family_bootstrap_and_disagreements(self):
  a=[r('a','f1','formal',True),r('b','f1','mixed',False),r('c','f2','formal',True),r('d','f2','mixed',False)]
  b=[r('a','f1','formal',False),r('b','f1','mixed',False),r('c','f2','formal',True),r('d','f2','mixed',True)]
  x=compare_models(a,b,replicates=100,seed=1)
  self.assertEqual(x['all']['paired_cases'],4)
  self.assertEqual(x['all']['paired_families'],2)
  self.assertEqual(x['all']['first_only_success'],1)
  self.assertEqual(x['all']['second_only_success'],1)
  self.assertEqual(x['all']['difference'],0)
 def test_unmatched_or_duplicate_cases_fail(self):
  a=[r('a','f1','formal',True)]
  with self.assertRaises(ValueError):compare_models(a,[])
  with self.assertRaises(ValueError):compare_models(a+a,a)
 def test_changed_variant_or_family_fails(self):
  a=[r('a','f1','formal',True)]
  with self.assertRaises(ValueError):compare_models(a,[r('a','f2','formal',True)])

if __name__=='__main__':unittest.main()
