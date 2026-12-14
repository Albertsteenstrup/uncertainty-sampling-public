import copy
import unittest

from utils.token_replay import response_tokens


class Tokenizer:
    all_special_ids=[128009]
    eos_token_id=128009
    pieces={0:'A',1:'B',128008:'<|eom_id|>',128009:'<|eot_id|>'}

    def decode(self,ids,**kwargs):return ''.join(self.pieces[i] for i in ids)


class ModelStopTokens(unittest.TestCase):
    def setUp(self):
        self.tokenizer=Tokenizer()
        self.entry={'prompt_token_ids':[7],'output_token_ids':[0,128008],
            'model_response':'A','reasoning_trace':'A','final_answer':'',
            'finish_reason':'stop','truncated':False}

    def replay(self,**kwargs):return response_tokens(self.entry,self.tokenizer,[7],**kwargs)

    def test_unregistered_model_eos_replays_exact_text_without_editing_saved_ids(self):
        before=copy.deepcopy(self.entry)
        with self.assertRaisesRegex(ValueError,'do not decode'):self.replay()
        got=self.replay(model_eos_token_ids=[128001,128008,128009])
        self.assertEqual(got.ids,[0]);self.assertEqual(got.offsets,[(0,1)])
        self.assertTrue(got.provenance['omitted_terminal_stop'])
        self.assertEqual(self.entry,before)

    def test_single_configured_eos_integer_is_supported(self):
        self.assertEqual(self.replay(model_eos_token_ids=128008).ids,[0])

    def test_registered_eos_keeps_existing_behavior(self):
        self.entry['output_token_ids']=[0,128009]
        self.assertEqual(self.replay().ids,[0])

    def test_model_eos_inside_recorded_text_is_retained(self):
        self.entry.update(model_response='A<|eom_id|>',reasoning_trace='A<|eom_id|>')
        self.assertEqual(self.replay(model_eos_token_ids=[128008]).ids,[0,128008])

    def test_wrong_text_or_multiple_omitted_tokens_reject(self):
        for ids in [[0,1,128008],[0,128008,128008]]:
            self.entry['output_token_ids']=ids
            with self.assertRaisesRegex(ValueError,'do not decode'):self.replay(model_eos_token_ids=[128008])

    def test_length_finish_or_missing_stop_evidence_rejects(self):
        for changes in [{'finish_reason':'length','truncated':True},{'truncated':True},{'finish_reason':None}]:
            self.entry.update(changes)
            with self.assertRaisesRegex(ValueError,'do not decode'):self.replay(model_eos_token_ids=[128008])

    def test_wrong_prompt_rejects_before_stop_handling(self):
        with self.assertRaisesRegex(ValueError,'prompt IDs differ'):
            response_tokens(self.entry,self.tokenizer,[8],model_eos_token_ids=[128008])

    def test_malformed_configured_ids_reject(self):
        for ids in [True,'128008',[True],[-1],[128008,'bad']]:
            with self.assertRaisesRegex(ValueError,'Malformed model EOS'):self.replay(model_eos_token_ids=ids)
