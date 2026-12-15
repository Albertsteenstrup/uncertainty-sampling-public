"""The CUDA repair must make only forced rows stable singleton distributions."""
import unittest
import torch
from scripts.patch_vllm_budget import ORIGINAL, rewrite_cuda_forcing


class BudgetPatchTest(unittest.TestCase):
    def test_forced_rows_are_point_masses_and_unforced_rows_are_unchanged(self):
        function = 'def apply(logits, active_indices, force_tokens):\n    active_indices_cpu = active_indices.tolist()\n    if True:\n        if True:\n            if True:\n'
        function += ORIGINAL+'\n    return logits\n'
        namespace = {}
        exec(compile(rewrite_cuda_forcing(function), '<patched CUDA block>', 'exec'), namespace)
        logits=torch.tensor([[0.1,0.2,0.3],[4.,2.,1.],[-3.,-2.,-1.]])
        before=logits.clone()
        result=namespace['apply'](logits,torch.tensor([0,2]),torch.tensor([2,1]))
        self.assertTrue(torch.equal(result[1],before[1]))
        self.assertEqual(result[0,2].item(),0.)
        self.assertTrue(torch.isneginf(result[0,:2]).all())
        for temperature in (0.6,1.,1.5):
            self.assertTrue(torch.equal((result[[0,2]]/temperature).softmax(-1),
                                        torch.tensor([[0.,0.,1.],[0.,1.,0.]])))

    def test_unknown_source_block_is_rejected(self):
        for source in ('different source',ORIGINAL+'\n'+ORIGINAL):
            with self.assertRaisesRegex(RuntimeError,'exactly one'):
                rewrite_cuda_forcing(source)
